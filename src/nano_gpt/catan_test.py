import torch

n_games = 66
n_sims = 10000
who_won = torch.randint(low=1, high=5, size=(n_sims, n_games))
#print(who_won)

# in how many rows did "4" win more than 37% of games?

# pct_4_per_sim = (who_won == 4).sum(dim=1) / n_games
# #print(count_4_wins)
# pct_gt_37 = (pct_4_per_sim > 0.37).sum() / n_sims
# print(pct_gt_37.item())


# in how any rows did *ANY* number win more than 37% of games?
#print(who_won)

n_games = 66
n_sims = 10000
who_won = torch.randint(low=1, high=5, size=(n_sims, n_games))
mode_per_sim = who_won.mode(dim=1).values.view(who_won.shape[0], 1)
pct_mode_won_per_sim = (who_won == mode_per_sim).sum(dim=1) / n_games
pct_mode_gt_37 = (pct_mode_won_per_sim > 0.37).sum() / n_sims
print(pct_mode_gt_37)