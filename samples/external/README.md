# External generalisation photos

This folder is for real photos that are **not** part of the ChessReD dataset, used to see how the
pipeline behaves on other boards, piece sets, lighting and camera angles (real-world generalisation,
which the notebook did not measure).

The project ships no external photos: we could not verify any third-party chessboard photo that is
both legally redistributable and similar to the ChessReD set. Good options:

1. **Your own photos** (best): photograph a physical board from a corner/side angle, whole board
   including the outer border visible, about 1–3 m away.
2. Photos under a clear reuse licence (e.g. CC BY / CC0 on Wikimedia Commons). Record the author,
   URL and licence.

Do not use digital board screenshots or AI-generated images.

## Register them

Copy the images here and create `sources.json` (see `sources.example.json`):

```json
[
  {"file": "my_board_01.jpg", "title": "Home board, evening light",
   "source": "own photo", "license": "own work",
   "side_to_move": "w", "ground_truth_fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"}
]
```

Then run `python scripts/prepare_samples.py --external-only`. They appear in the gallery as a
separate "external" group.
