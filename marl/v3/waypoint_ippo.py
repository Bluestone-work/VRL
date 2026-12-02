"""Independent, parameter-shared PPO over the same local references as the 12-action DQN."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from marl.v3.centerline_actions import NAVIGATION_ACTION_IDS
from marl.v3.waypoint_dqn import FEATURES, WaypointController


class WaypointActorCritic(nn.Module):
    def __init__(self, action_ids=NAVIGATION_ACTION_IDS, observation_size=FEATURES + 2):
        super().__init__()
        self.action_ids = tuple(action_ids)
        size = len(self.action_ids)
        self.encoder = nn.LSTM(observation_size, 32, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(32 + size, 64), nn.ReLU())
        self.actor = nn.Linear(64, size)
        self.critic = nn.Linear(64, 1)

    def forward(self, history, mask):
        outputs, _ = self.encoder(history)
        z = self.fusion(torch.cat([outputs[:, -1], mask.float()], dim=1))
        return self.actor(z).masked_fill(~mask, -1e8), self.critic(z).squeeze(-1)


class IPPOWaypointController(WaypointController):
    def __init__(self, ep, ctx, config, policy, *, training=False, seed=0):
        super().__init__(ep, ctx, config, centerline=True, action_ids=policy.action_ids,
                         policy=policy, collect=training, seed=seed, reward_design='combined')
        self.sampling_rng = torch.Generator().manual_seed(seed)
        self.owners = []

    def choose_policy_action(self, history, mask):
        with torch.no_grad():
            logits, _ = self.policy(torch.from_numpy(history[None]), torch.from_numpy(mask[None]))
            if self.collect:
                return torch.multinomial(logits.softmax(-1), 1, generator=self.sampling_rng).item()
            return logits.argmax(-1).item()

    def end_transition(self, i, history=None, mask=None):
        if self.pending[i] is not None:
            self.owners.append(i)
        super().end_transition(i, history, mask)


def advantages_by_cluster(owners, rewards, discounts, values, gae_lambda):
    """Terminal discounts cut traces at target arrival, loss, takeover, and episode end."""
    following_value = np.zeros(max(owners) + 1)
    following_advantage = np.zeros_like(following_value)
    advantages = np.empty(len(owners), dtype=np.float32)
    for t in reversed(range(len(owners))):
        i = owners[t]
        delta = rewards[t] + discounts[t] * following_value[i] - values[t]
        advantages[t] = delta + discounts[t] * gae_lambda * following_advantage[i]
        following_value[i] = values[t]
        following_advantage[i] = advantages[t]
    return advantages


@torch.no_grad()
def training_batch(controller, gae_lambda):
    history, mask, actions, rewards, _, _, discounts = zip(*controller.transitions)
    history = np.stack(history)
    mask = np.stack(mask)
    actions = np.asarray(actions, dtype=np.int64)
    assert len(actions) == len(controller.owners) and mask[np.arange(len(actions)), actions].all()
    logits, values = controller.policy(torch.from_numpy(history), torch.from_numpy(mask))
    log_prob = Categorical(logits=logits).log_prob(torch.from_numpy(actions)).numpy()
    values = values.numpy()
    advantages = advantages_by_cluster(controller.owners, rewards, discounts, values, gae_lambda)
    return history, mask, actions, log_prob, advantages, advantages + values


def ppo_update(net, optimizer, batches, rng, *, epochs, batch_size, clip, entropy_weight):
    history, mask, actions, old_probs, advantages, returns = [
        torch.from_numpy(np.concatenate(x)) for x in zip(*batches)]
    updates = 0
    for _ in range(epochs):
        permutation = rng.permutation(len(actions))
        for start in range(0, len(actions), batch_size):
            ix = permutation[start:start + batch_size]
            logits, values = net(history[ix], mask[ix])
            policy = Categorical(logits=logits)
            ratio = (policy.log_prob(actions[ix]) - old_probs[ix]).exp()
            adv = advantages[ix]
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
            objective = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
            loss = -objective.mean() + .5 * (values - returns[ix]).square().mean() - entropy_weight * policy.entropy().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite IPPO loss')
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), .5)
            optimizer.step()
            updates += 1
    return updates
