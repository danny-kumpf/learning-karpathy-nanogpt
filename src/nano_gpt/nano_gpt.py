import torch.nn as nn
import torch.nn.functional as F
import torch
import os
from pathlib import Path
import matplotlib.pyplot as plt

"""
This file is a slightly cleaned-up version of "nano_gpt.ipynb".

I've structured things to allow some easier experiments, like training
many models of various sizes and comparing their validation loss.

There are still some globals, and a full cleanup would remove these.
"""

## GLOBALS
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"{device=}")

## Generate training data
print(f"{Path.cwd()=}")
with open(Path("src", "nano_gpt", "tiny_shakespeare.txt"), 'r') as f:
    print("reading...")
    dataset = f.read()
print(f"{len(dataset)=}")

## Generate the vocab dicts
vocab = sorted(list(set(list(dataset))))
vocab_sz = len(vocab)
print(f"vocab: {vocab}")
print(f"{vocab_sz=}")

s_to_i = {c:i for i, c in enumerate(vocab)}
i_to_s = {i:c for i, c in enumerate(vocab)}

print(f"{s_to_i=}")
print(f"{i_to_s=}")

def encode(string):
    return torch.tensor([s_to_i[c] for c in string], device=device)

def decode(ints: torch.tensor):
    return "".join(i_to_s[i.item()] for i in ints.view(-1))

## Generate the training data.

def create_splits(dataset: str, train_frac=0.9):
    # [len,]
    embedded_full = torch.tensor([s_to_i[c] for c in dataset])
    print(f"{embedded_full.shape=}")
    train_set = embedded_full[:int(train_frac*embedded_full.nelement())]
    print(f"{train_set.shape=}")
    val_set = embedded_full[int(train_frac*embedded_full.nelement()):]
    print(f"{val_set.shape=}")
    return train_set, val_set

def get_batch(split, batch_size, ctx_len):
    start_idxs = torch.randint(low=0, high=(split.nelement() - ctx_len - 1), size=(batch_size,1))

    # naive loop way:
    # x_batch = torch.zeros((batch_size, ctx_len))
    # y_batch = torch.zeros((batch_size, ctx_len))
    # for i in range(batch_size):
    #     x_batch[i,:] = the_set[start_idxs[i]:start_idxs[i] + ctx_len]
    #     y_batch[i,:] = the_set[start_idxs[i]+1:start_idxs[i] + ctx_len + 1]

    # more efficient, list comp + torch.stack:
    x_batch = torch.stack([split[i:i + ctx_len] for i in start_idxs])
    y_batch = torch.stack([split[i + 1:i + ctx_len + 1] for i in start_idxs])
    x_batch, y_batch = x_batch.to(device), y_batch.to(device)
    return x_batch, y_batch

@torch.no_grad()
def estimate_loss(model, ctx_len, batch_sz, train_split, val_split):
    """
    Run on a larger batch to estimate the loss on each split
    """
    was_training = model.training
    model.eval()
    losses = dict()
    for split_name, split in {"train": train_split, "val": val_split}.items():
        split_losses = torch.zeros(5)
        for i in range(split_losses.nelement()):
            x, y = get_batch(split, batch_sz, ctx_len)
            #print(f"[estimate_loss] {x.shape=}, {y.shape=}")
            _, loss = model(x, y)
            split_losses[i] = loss.mean(dim=0)
        losses[split_name] = split_losses.mean()
    
    if was_training:
        model.train()
    return losses

class AttentionHead(nn.Module):
    def __init__(self, n_embd, head_size, drop_frac, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.h = head_size
        self.key = nn.Linear(n_embd, self.h, bias=False)
        self.query = nn.Linear(n_embd, self.h, bias=False)
        self.value = nn.Linear(n_embd, self.h, bias=False)
        self.dropout = nn.Dropout(drop_frac)
    
    def forward(self, x):
        # x here is [Batch_sz, Ctx_len, n_emb]
        B, T, C = x.shape
        k = self.key(x) # B, T, h
        q = self.query(x) # B, T, h
        v = self.value(x) # B, T, h

        weights = q @ k.transpose(-2, -1) * self.h**-0.5 # B, T, T

        # efficiency: store the tril using register_buffer
        weights = weights.masked_fill(torch.tril(torch.ones(T, T, device=device)) == 0, -torch.inf)
        weights = weights.softmax(dim=-1)

        # I don't really understand why we do this now instead of at the end?
        weights = self.dropout(weights)
        return weights @ v # B, T, h 
    
class MultiAttentionHead(nn.Module):
    def __init__(self, n_embd, head_size, n_heads, drop_frac, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.heads = nn.ModuleList([AttentionHead(n_embd, head_size, drop_frac) for _ in range(n_heads)])
        self.proj = nn.Linear(n_heads * head_size, n_embd)
        self.dropout = nn.Dropout(drop_frac)

    def forward(self, x):
        # x: n_batch, <=ctx_len, n_embd
        # head[x] -> B, T, h
        # cat n of those dim -1: -> B, T, n*h
        x = torch.cat([head(x) for head in self.heads], dim=-1)
        x = self.proj(x)
        return self.dropout(x)

class FeedForward(nn.Module):
    def __init__(self, n_embd, drop_frac, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(drop_frac)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, head_size, n_heads, drop_frac, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # The arg here is the dimensions over which to take the mean/std. We
        # want to take the mean/std of each char/example separately; so this
        # is just 1d n_embd.
        self.ln1 = nn.LayerNorm((n_embd,))

        self.multi_attn_head = MultiAttentionHead(n_embd, head_size, n_heads, drop_frac)
        self.ln2 = nn.LayerNorm((n_embd,))
        self.ffd = FeedForward(n_embd, drop_frac)

    def forward(self, x):
        #print(f"Block, start: {x.shape=}")
        x = self.ln1(x)
        #print(f"Block, after ln1: {x.shape=}")
        x = x + self.multi_attn_head(x) # residual connection
        #print(f"Block, after mha: {x.shape=}")
        x = self.ln2(x)
        #print(f"Block, after ln2: {x.shape=}")
        x = x + self.ffd(x) # residual connection
        #print(f"Block, after ffd: {x.shape=}")
        return x

class MyGPT(nn.Module):
    def __init__(self, hparams):
        super().__init__()
        self.ctx_len = hparams.ctx_len
        self.n_embd = hparams.n_embd
        head_size = hparams.n_embd // hparams.n_heads
        self.char_embedding = torch.nn.Embedding(hparams.vocab_sz, hparams.n_embd)
        self.pos_embedding = torch.nn.Embedding(hparams.ctx_len, hparams.n_embd)
        self.blocks = nn.Sequential(*[Block(hparams.n_embd, head_size, hparams.n_heads, hparams.drop_frac) for _ in range(hparams.n_blocks)])
        self.lnorm = nn.LayerNorm((hparams.n_embd,))
        self.final_linear = nn.Linear(hparams.n_embd, hparams.vocab_sz)

        # better init, not covered in his videos, need to look into this
        self.apply(self._init_weights)
    
    # TODO: copy-pasted with no changes. He didn't talk about this, it just 
    #       showed up in his final outputs. Will ask Claude.
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x, targets=None):

        # x: [n_ex, ctx_len]. Karpathy calls these "B, T" (batch, time)
        x_char_emb = self.char_embedding(x) # B, T, n_embd
        #print(f"{x_char_emb[0,0,:]=}")

        # x: B, T
        # pos_emb: ctx, emb
        # we want to inex using x and get B, T, emb out.
        # So we want to index using a B, T array. The values at each B, T location
        # should be the position along the 1 dim. 
        B, T = x.shape
        x_pos_emb = self.pos_embedding(torch.ones(B, T, dtype=torch.long, device=device) * torch.arange(0, T, dtype=torch.long, device=device)) # B, T, emb
        #print(f"GPT: {x_pos_emb[0,0,:]=}")
        
        x = self.blocks(x_char_emb + x_pos_emb)
        x = self.lnorm(x)
        logits = self.final_linear(x) # B, T, vcb_sz
        #print(f"GPT: {logits[0,0,:]=}")

        if targets is None:
            return logits, None

        # to get cross_entropy to work, we can concat the two batch dimensions.
        # here, we're doing a separate calculation for each char in the context,
        # for each example in the batch.
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, context, max_new_tokens):
        # we want to set this up so that we pass in the full context, not 
        # just a single character (even though for now we only accept one char)
        # context: [n_ex, ctx_len]

        for _ in range(max_new_tokens):
            # trim second dim to ctx_len
            logits, loss = self.forward(context[:, -self.ctx_len:])
        
            # logits: [n_ex, ctx_len, vocab_size]
            # it's the logits for each char in the context (for each example)
            # but we are only predicting the *next* character, not all the
            # intermediate chars in the context. so:
            logits = logits[:, -1, :].squeeze(dim=1) # now it's [B, C]
            
            # probs is now [B, C]
            probs = logits.softmax(dim=1)

            # new_ix: [B, 1]
            new_ix = torch.multinomial(probs, 1, replacement=True)

            # So what we have here in new_ix is a new *column* to append to 
            # context. It's a new character, for each row in the batch.
            context = torch.cat((context, new_ix), dim=1)
        return context
    
## Basic training loop

class ModelHyperparams:
    """
    Hyperparameters used in the model itself
    """
    def __init__(self,
                 n_embd: int, 
                 ctx_len: int, 
                 n_blocks: int,
                 n_heads: int,
                 drop_frac: float,
                 vocab_sz: int):
        self.n_embd=n_embd
        self.ctx_len=ctx_len
        self.n_blocks=n_blocks
        self.n_heads=n_heads
        self.drop_frac=drop_frac
        self.vocab_sz=vocab_sz

class TrainingHyperparams:
    """
    Hyperparameters used for training the model
    """
    def __init__(self,
                 learning_rate,
                 batch_sz,
                 eval_interval,
                 max_iters,
                 weight_decay):
        self.learning_rate = learning_rate
        self.batch_sz = batch_sz
        self.eval_interval = eval_interval
        self.max_iters = max_iters
        self.weight_decay = weight_decay

def create_and_train(model_hparams, training_hparams, train_split, val_split):
    model = MyGPT(model_hparams)
    model.to(device)
    n_params = sum(p.nelement() for p in model.parameters())
    print(f"Number of params: {n_params}")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_hparams.learning_rate,
        weight_decay=training_hparams.weight_decay)
    min_val_loss = torch.inf
    last_saved_model = ""
    for i in range(training_hparams.max_iters):
        # every once in a while evaluate the loss on train and val sets
        if i % training_hparams.eval_interval == 0:
            losses = estimate_loss(model, model_hparams.ctx_len, 2*training_hparams.batch_sz, train_split, val_split)
            print(f"step {i}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            if losses["val"] < min_val_loss:
                if len(last_saved_model) > 0: 
                    os.remove(last_saved_model)
                last_saved_model = f"model_{losses['val']:.4f}.pt"
                torch.save(model.state_dict(), last_saved_model)
                min_val_loss = losses['val']
            else:
                print(f"Validation loss did not decrease. Exiting.")
                break

        x, y = get_batch(train_split, batch_size=training_hparams.batch_sz, ctx_len=model_hparams.ctx_len)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        #break

    losses = estimate_loss(model, model_hparams.ctx_len, 2*training_hparams.batch_sz, train_split, val_split)
    print(f"step {i}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    print(f"N_params: {n_params}, Smallest validation loss: {min_val_loss}")
    return model, n_params, min_val_loss


def generate_from(model, n_new_tokens, starting_str=None, out_path=None):
    if starting_str is None:
        start_ctx = torch.zeros(1, 1, dtype=torch.long, device=device)
    else:
        start_ctx = encode(starting_str).view(1, -1)
    new_context = model.generate(start_ctx, n_new_tokens)
    output = decode(new_context)
    print("First 500 characters:")
    print(output[:500])
    if out_path is None:
        return
    with open(out_path, 'w') as f:
        f.write(output)



if __name__ == "__main__":

    ## Basic test, 6 models of various sizes
    N_MODELS = 6
    n_heads = torch.arange(1, N_MODELS + 1)
    n_blocks = torch.arange(1, N_MODELS + 1)
    n_embds = 64 * n_heads
    ctx_lens = 4 * 2 ** n_heads

    ## Trying to distinguish better between the last two above
    # N_MODELS = 6
    # n_heads = torch.tensor([5, 6, 6, 5, 6, 6])
    # n_blocks = torch.tensor([5, 5, 5, 6, 6, 6])
    # n_embds = 64 * n_heads
    # ctx_lens = torch.tensor([128, 128, 256, 128, 128, 256])

    ## A bunch of the same model, with different fractions of training data
    # N_MODELS = 6
    # n_heads = 5 * torch.ones((N_MODELS,), dtype=torch.long)
    # n_blocks = 5 * torch.ones((N_MODELS,), dtype=torch.long)
    # n_embds = 64 * n_heads
    # ctx_lens = 128 * torch.ones((N_MODELS,), dtype=torch.long)
    # traning_fracs = torch.linspace(0.3, 0.9, N_MODELS)

    
    # For each model, what fraction of the data will be used for training.
    traning_fracs = 0.9 * torch.ones((N_MODELS,))

    n_params = torch.zeros((N_MODELS,), dtype=torch.long)
    val_losses = torch.zeros((N_MODELS,))
    training_hparams = TrainingHyperparams(
        learning_rate = 3e-4,
        batch_sz = 64,
        eval_interval = 500,
        max_iters = 5000,
        weight_decay = 0.1 # up from default (0.01 I think)
    )
    for i in range(N_MODELS):
        print("\n****")
        print(f"TRAINING model {i+1} / {N_MODELS}")
        print(f"Training set fraction: {traning_fracs[i]}")
        
        # dataset is a global created above
        train_split, val_split = create_splits(dataset, traning_fracs[i])

        model_hparams = ModelHyperparams(
            n_embd = n_embds[i],
            ctx_len = ctx_lens[i],
            n_blocks = n_blocks[i],
            n_heads = n_heads[i],
            drop_frac = 0.2,
            vocab_sz = vocab_sz
        )
        model, n_pars, min_val_loss = create_and_train(model_hparams, training_hparams, train_split, val_split)
        n_params[i] = n_pars
        val_losses[i] = min_val_loss
        print(f"Finished training model {i+1} / {N_MODELS}")
        print(f"  Training frac: {traning_fracs[i]}")
        print(f"       N params: {n_pars}")
        print(f"       Val Loss: {min_val_loss}")
        print("***\n")
    
    print("Final:")
    print(f" {"N Params":10s} | Val Losses")
    for i in range(N_MODELS):
        print(f" {n_params[i]:10d} | {val_losses[i]:.4f}")
    
    plt.figure()
    plt.title("Validation Loss vs Model Size")
    plt.scatter(n_params, val_losses)
    plt.xlabel("Model Size (n parameters)")
    plt.ylabel("Validation Loss")
    plt.grid()
    plt.show()
