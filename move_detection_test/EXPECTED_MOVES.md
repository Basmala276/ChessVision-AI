# Move Detection test pairs: original ChessReD photos (ChessReD2K test split)

Each expected move is verified from the dataset annotations (annotations.json): the "after" board equals the "before" board plus exactly this one legal move (checked with python-chess). The photos are unedited copies of the dataset files (SHA-256 below).

## Pair 1 (also the top-level before.jpg / after.jpg)
- Files: `pair_1/before.jpg` = `G000_IMG042.jpg` (image id 42), `pair_1/after.jpg` = `G000_IMG043.jpg` (image id 43); game 0, move 42 -> 43
- Side that moved: **White**
- Expected move: **dxc5** (UCI `d4c5`)
- Piece: White Pawn, d4 -> c5, captures Black Knight
- Board before: `r3r1k1/5pp1/p1p4p/1pnp2P1/1P1P4/P2nP1K1/1B1N2P1/R3R3`
- Board after: `r3r1k1/5pp1/p1p4p/1pPp2P1/1P6/P2nP1K1/1B1N2P1/R3R3`
- SHA-256 before/after: `ab3271bd6f67add314f10f1c4b3eb1acc1c663ec62bef98d58c6dd763173393a` / `f77eec16e553474b612b9c15705a50f274a73123ced0abe7eedf64e45b5e67b6`

## Pair 2
- Files: `pair_2/before.jpg` = `G033_IMG035.jpg` (image id 3939), `pair_2/after.jpg` = `G033_IMG036.jpg` (image id 3940); game 33, move 35 -> 36
- Side that moved: **Black**
- Expected move: **Nf6** (UCI `e4f6`)
- Piece: Black Knight, e4 -> f6
- Board before: `rq3rk1/1p2bppp/p3b3/P2pp3/BPP1n3/4RN2/5PPP/1QB1K2R`
- Board after: `rq3rk1/1p2bppp/p3bn2/P2pp3/BPP5/4RN2/5PPP/1QB1K2R`
- SHA-256 before/after: `cb3febf5ff37409261544ad0689ed69742890defdcc09b26f105b26207a9c2a5` / `6e637952be65098506cc60d8a1255ad5e536711f3d6cccdf65a621ad799118cc`

## Pair 3
- Files: `pair_3/before.jpg` = `G076_IMG053.jpg` (image id 8430), `pair_3/after.jpg` = `G076_IMG054.jpg` (image id 8431); game 76, move 53 -> 54
- Side that moved: **Black**
- Expected move: **Rxe4** (UCI `e5e4`)
- Piece: Black Rook, e5 -> e4, captures White Bishop
- Board before: `6k1/1pq2p1p/p5p1/3Rr3/4B2P/1Q2P3/PP3PP1/6K1`
- Board after: `6k1/1pq2p1p/p5p1/3R4/4r2P/1Q2P3/PP3PP1/6K1`
- SHA-256 before/after: `e19c9768bf2a159dcbb978c07645bc7dc6ae4978a6f7d88f1192f5273e09f6a5` / `90f53afc8fabc27925b6f028afbe9ad4a59b881ef8fd2063a1e9223d70d3f1ae`
