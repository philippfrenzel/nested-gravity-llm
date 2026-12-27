# Fix rounds

Round 1: Required #1 (unvalidated `anchor_fraction`, crash without paragraph starts), Required #2 (call sites of `normalize_local_force` and `text_anchor_fraction` untested)
  - Outcome: both fixed. #1 in 6437164, #2 in 417cb1f (tests only; the three call-site mutations tried now fail). Optional and Nit findings left alone.
