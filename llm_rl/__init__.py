"""Chess reinforcement learning for a language model on Tinker.

The default model is Inkling 2 Small (``thinkingmachines/Inkling-2-Small``).
Inkling 2 Mini's free id is an optional smoke test. Nothing in this package
reads an API key from source code. Live calls use the ``TINKER_API_KEY``
environment variable and are off unless you pass ``--spend``.

See ``docs/LLM_RL_TINKER.md``.
"""

__version__ = "0.1.0"
