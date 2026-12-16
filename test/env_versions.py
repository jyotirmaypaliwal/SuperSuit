"""Select the environment versions provided by the test dependencies."""

try:
    from mpe2 import simple_spread_v4 as simple_spread
except ImportError:
    from mpe2 import simple_spread_v3 as simple_spread

try:
    from pettingzoo.butterfly import (
        knights_archers_zombies_v11 as knights_archers_zombies,
    )
except ImportError:
    from pettingzoo.butterfly import (
        knights_archers_zombies_v10 as knights_archers_zombies,
    )


__all__ = ["knights_archers_zombies", "simple_spread"]
