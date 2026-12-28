# Fix rounds

Restarted: the human chose "[F] Fix blockers first" at the ship gate. (Before that, round 1 fixed review findings #1 and #2 in 6437164 and 417cb1f.)

Round 1: ship blocker, unsafe `torch.load(..., weights_only=False)` in `chat_app.py`, plus the other places with the same problem (test loader without `weights_only`, `torch` versions where `weights_only=True` is bypassable)
  - Outcome: fixed. Chat loader in f4fcfe9 (new test ran the injected code before the fix, not after), test loader in cc41917, `torch>=2.6.0` in 8fd72c2. 28 of 28 tests pass; R0 to R3 checkpoints still load and give the recorded output. The remaining "Recommended fixes" of the ship decision are left alone, they were not blockers.
