"""Intrinsic rewards that any recipe can add to its algorithm.

Each is the target of a config in `config/intrinsic_reward/` and takes the
algorithm and `encoder`, a function that returns a fresh observation encoder
for the recipe's observations. It builds whatever networks it needs on top of
that encoder, so a recipe adds any of them the same way:

    if cfg.intrinsic_reward:
        algorithm = instantiate(cfg.intrinsic_reward)(algorithm, encoder=observation_extractor)
"""

import flax.linen as nn

from boonta.algorithms.wrappers import RND
from boonta.networks import FeatureExtractor, Network


def rnd(algorithm, encoder, *, features: int, hidden: list[int], **settings):
    """Random network distillation: a predictor learns to match a fixed random network."""

    def network(head):
        return Network(feature_extractor=FeatureExtractor(observation_extractor=encoder()), head=head)

    layers = [layer for width in hidden for layer in (nn.Dense(width), nn.relu)]
    return RND(
        algorithm=algorithm,
        random_network=network(nn.Dense(features)),
        predictor_network=network(nn.Sequential([*layers, nn.Dense(features)])),
        critic_network=network(nn.Dense(1)),
        **settings,
    )
