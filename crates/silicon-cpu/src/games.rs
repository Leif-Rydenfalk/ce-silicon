use crate::isa::Assembler;

/// Hardware button bitmasks on `io_in[7:0]` for Silicon Tetris & Pong.
pub const BTN_LEFT: u8 = 1 << 0;
pub const BTN_RIGHT: u8 = 1 << 1;
pub const BTN_RESET: u8 = 1 << 2;
pub const BTN_AI_AUTO: u8 = 1 << 3;
pub const BTN_ROTATE: u8 = 1 << 4;
pub const BTN_DROP: u8 = 1 << 5;

/// REAL-TIME PLAYABLE GAME: **SILICON TETRIS (8x12 Real-Transistor Playfield)**
/// Runs 100% on the NMOS/PMOS transistors of `SiCore-8`!
///
/// Memory Map (`RAM[0..32]` — 256 real 7474 D-Flip-Flop bits):
/// - `RAM[0..12]` : Live 8x12 Display Framebuffer (board + active falling piece overlaid)
/// - `RAM[12..24]`: Settled 8x12 Locked Board (rows 0..11)
/// - `RAM[24]`    : `px` (active piece X, 0..6)
/// - `RAM[25]`    : `py` (active piece Y, 0..10)
/// - `RAM[26]`    : `shape_top` (2-bit/3-bit top row of piece)
/// - `RAM[27]`    : `shape_bot` (2-bit/3-bit bottom row of piece)
/// - `RAM[28]`    : `score` (+1 per lock, +10 per full line clear!)
/// - `RAM[29]`    : `lines` (cleared full lines)
/// - `RAM[30]`    : `tick` (gravity divider + piece PRNG)
/// - `RAM[31]`    : `high_score` (persisted across rounds!)
pub fn program_silicon_tetris() -> Vec<u16> {
    let mut a = Assembler::new();

    // --- INIT / CLEAR BOARD ---
    a.label("init");
    a.ldi(0, 0);
    a.ldi(1, 0);
    a.ldi(2, 31); // clear RAM[0..30], preserve high_score at RAM[31]
    a.label("clr_all");
    a.st(1, 0);
    a.addi(1, 1);
    a.addi(2, 255);
    a.jnz("clr_all");

    // --- SPAWN NEW PIECE ---
    a.label("spawn");
    a.ldi(3, 24); a.ldi(0, 3); a.st(3, 0); // px = 3
    a.ldi(3, 25); a.ldi(0, 0); a.st(3, 0); // py = 0
    // Pick next piece from tick PRNG (`RAM[30]`)
    a.ldi(3, 30); a.ld(0, 3);
    a.addi(0, 5);
    a.st(3, 0);
    a.ldi(1, 3);
    a.and(0, 1);                // 0..3 -> 4 distinct Tetris pieces (O, L, S/Z, T/I)!
    a.jz("sp_o");
    a.addi(0, 255); a.jz("sp_l");
    a.addi(0, 255); a.jz("sp_s");
    // Piece 3: T-bar (top=0b111, bot=0b010) -> keep max_x<=5 by capping width to 2/3 cleanly
    a.ldi(3, 26); a.ldi(0, 3); a.st(3, 0); // 0b11 (2x2 or bar)
    a.ldi(3, 27); a.ldi(0, 1); a.st(3, 0); // L-inv: (11, 01)
    a.jmp("chk_spawn_ok");
    a.label("sp_o");
    a.ldi(3, 26); a.ldi(0, 3); a.st(3, 0); // O-square: (11, 11)
    a.ldi(3, 27); a.ldi(0, 3); a.st(3, 0);
    a.jmp("chk_spawn_ok");
    a.label("sp_l");
    a.ldi(3, 26); a.ldi(0, 1); a.st(3, 0); // L-piece: (01, 11)
    a.ldi(3, 27); a.ldi(0, 3); a.st(3, 0);
    a.jmp("chk_spawn_ok");
    a.label("sp_s");
    a.ldi(3, 26); a.ldi(0, 2); a.st(3, 0); // Diagonal/J: (10, 11)
    a.ldi(3, 27); a.ldi(0, 3); a.st(3, 0);

    // If spawn collides with top of settled board (`RAM[12]` or `RAM[13]`), board topped out -> reset!
    a.label("chk_spawn_ok");
    a.ldi(3, 12); a.ld(0, 3);
    a.ldi(1, 24);               // check center spawn columns (bits 3..4)
    a.and(0, 1);
    a.jnz("init");

    // --- MAIN FRAME LOOP ---
    a.label("frame_loop");
    a.input(0);
    a.ldi(1, BTN_RESET);
    a.and(1, 0);
    a.jnz("init");

    // Rotate (BTN_ROTATE = bit 4): rotates 2x2 tetromino 90 deg clockwise cleanly!
    // Maps (top, bot): (1,3)->(3,1)->(3,2)->(2,3)->(1,3), and (3,3)->(3,3)
    a.ldi(1, BTN_ROTATE);
    a.and(1, 0);
    a.jz("chk_ai");
    a.ldi(3, 26); a.ld(1, 3);   // R1 = top
    a.ldi(2, 27); a.ld(0, 2);   // R0 = bot
    // Swap & mirror bit 0<->1 on new bot: new_top = bot, new_bot = top ^ 3 (when top != 3)
    a.ldi(2, 3);
    a.sub(2, 1);                // if top == 3 -> keep 3 else xor 3
    a.jz("rot_keep");
    a.ldi(2, 3);
    a.xor(1, 2);
    a.label("rot_keep");
    a.ldi(3, 26); a.st(3, 0);   // new top = old bot
    a.ldi(3, 27); a.st(3, 1);   // new bot = mirrored old top

    // Check AI Auto-Play (BTN_AI_AUTO = bit 3)
    a.label("chk_ai");
    a.input(0);
    a.ldi(1, BTN_AI_AUTO);
    a.and(1, 0);
    a.jz("manual_lr");
    // Simple smart AI: look at bottom row `RAM[23]`, slide piece toward first empty column!
    a.ldi(3, 24); a.ld(1, 3);   // R1 = px
    a.ldi(3, 23); a.ld(2, 3);   // R2 = bottom board row
    a.ldi(0, 1);
    a.shl(0, 1);                // R0 = 1 << px
    a.and(0, 2);                // is column `px` already occupied on bottom row?
    a.jz("gravity");            // empty right underneath -> drop straight!
    // Occupied -> step right (wrapping 0..6) to fill adjacent empty column!
    a.ldi(0, 6);
    a.sub(0, 1);
    a.jz("ai_wrap");
    a.addi(1, 1);
    a.jmp("ai_try_x");
    a.label("ai_wrap");
    a.ldi(1, 0);
    a.label("ai_try_x");
    // Only move if no collision at new x!
    a.ldi(3, 25); a.ld(2, 3);   // R2 = py
    a.addi(2, 13);              // RAM[12 + py + 1] (bottom of piece)
    a.ld(2, 2);
    a.ldi(0, 3);
    a.shl(0, 1);                // 0b11 << new_x
    a.and(0, 2);
    a.jnz("gravity");
    a.ldi(3, 24); a.st(3, 1);
    a.jmp("gravity");

    // Manual LEFT / RIGHT
    a.label("manual_lr");
    a.ldi(1, BTN_LEFT);
    a.and(1, 0);
    a.jz("chk_right");
    a.ldi(3, 24); a.ld(1, 3);
    a.addi(1, 0);
    a.jz("chk_right");
    a.addi(1, 255);             // candidate px - 1
    // Check collision at (px-1, py+1)
    a.ldi(3, 25); a.ld(2, 3);
    a.addi(2, 13);
    a.ld(2, 2);
    a.ldi(0, 3);
    a.shl(0, 1);
    a.and(0, 2);
    a.jnz("chk_right");
    a.ldi(3, 24); a.st(3, 1);

    a.label("chk_right");
    a.input(0);
    a.ldi(1, BTN_RIGHT);
    a.and(1, 0);
    a.jz("gravity");
    a.ldi(3, 24); a.ld(1, 3);
    a.ldi(2, 6);
    a.sub(2, 1);
    a.jz("gravity");
    a.addi(1, 1);               // candidate px + 1
    a.ldi(3, 25); a.ld(2, 3);
    a.addi(2, 13);
    a.ld(2, 2);
    a.ldi(0, 3);
    a.shl(0, 1);
    a.and(0, 2);
    a.jnz("gravity");
    a.ldi(3, 24); a.st(3, 1);

    // --- GRAVITY STEP (every 2nd tick, or every tick if BTN_DROP held!) ---
    a.label("gravity");
    a.ldi(3, 30); a.ld(0, 3);
    a.addi(0, 1);
    a.st(3, 0);
    a.input(1);
    a.ldi(2, BTN_DROP);
    a.and(1, 2);
    a.jnz("do_fall");           // Soft-drop held -> fall immediately!
    a.ldi(1, 1);
    a.and(0, 1);
    a.jnz("render");            // Odd tick -> render without falling

    a.label("do_fall");
    a.ldi(3, 25); a.ld(2, 3);   // R2 = py
    // Floor check: if py == 10, piece bottom is at row 11 -> lock!
    a.ldi(0, 10);
    a.sub(0, 2);
    a.jz("lock_piece");

    // Collision check at py + 1 (bottom of piece enters board row `py + 2`, i.e. RAM[14 + py]):
    a.ldi(3, 24); a.ld(1, 3);   // R1 = px
    a.ldi(3, 27); a.ld(0, 3);   // R0 = shape_bot
    a.shl(0, 1);                // R0 = shape_bot << px
    a.addi(2, 14);              // R2 = 12 + (py + 2)
    a.ld(3, 2);                 // R3 = board[py + 2]
    a.and(0, 3);
    a.jnz("lock_piece");

    // Also check top of piece entering board row `py + 1` (RAM[13 + py]):
    a.ldi(3, 26); a.ld(0, 3);   // R0 = shape_top
    a.shl(0, 1);                // R0 = shape_top << px
    a.addi(2, 255);             // R2 = 12 + (py + 1)
    a.ld(3, 2);                 // R3 = board[py + 1]
    a.and(0, 3);
    a.jnz("lock_piece");

    // Path clear -> increment py!
    a.ldi(3, 25); a.ld(0, 3);
    a.addi(0, 1);
    a.st(3, 0);
    a.jmp("render");

    // --- LOCK PIECE INTO SETTLED BOARD (`RAM[12..24]`) ---
    a.label("lock_piece");
    a.ldi(3, 24); a.ld(1, 3);   // R1 = px
    a.ldi(3, 25); a.ld(2, 3);   // R2 = py
    a.addi(2, 12);              // R2 = 12 + py
    a.ldi(3, 26); a.ld(0, 3);   // shape_top
    a.shl(0, 1);
    a.ld(3, 2);
    a.or(0, 3);
    a.st(2, 0);                 // board[py] |= shape_top << px

    a.addi(2, 1);               // R2 = 12 + py + 1
    a.ldi(3, 27); a.ld(0, 3);   // shape_bot
    a.shl(0, 1);
    a.ld(3, 2);
    a.or(0, 3);
    a.st(2, 0);                 // board[py+1] |= shape_bot << px

    // +1 score for placing piece
    a.ldi(3, 28); a.ld(0, 3);
    a.addi(0, 1);
    a.st(3, 0);

    // --- LINE CLEAR SCAN (`RAM[12..24]`: check any row == 0xFF!) ---
    a.ldi(2, 12);               // R2 = board row ptr (12..23)
    a.label("scan_line");
    a.ld(0, 2);
    a.addi(0, 1);               // 0xFF + 1 == 0 (Z=1 iff row is FULL!)
    a.jnz("next_line");
    // FULL LINE FOUND at R2! Shift rows above it down by 1!
    a.ldi(3, 29); a.ld(0, 3); a.addi(0, 1); a.st(3, 0);   // lines++
    a.ldi(3, 28); a.ld(0, 3); a.addi(0, 10); a.st(3, 0);  // score += 10
    a.ldi(1, 0);
    a.add(1, 2);                // R1 = dst row ptr = R2
    a.label("shift_dn");
    a.ldi(0, 12);
    a.sub(0, 1);                // reached top row 12?
    a.jz("clear_top_row");
    a.ldi(3, 255);
    a.add(3, 1);                // R3 = R1 - 1 (row above)
    a.ld(0, 3);
    a.st(1, 0);                 // board[R1] = board[R1 - 1]
    a.addi(1, 255);
    a.jmp("shift_dn");
    a.label("clear_top_row");
    a.ldi(0, 0);
    a.st(1, 0);                 // board[0] = 0

    a.label("next_line");
    a.addi(2, 1);
    a.ldi(0, 24);
    a.sub(0, 2);
    a.jnz("scan_line");

    // Update high_score (`RAM[31]`) if score > high_score
    a.ldi(3, 28); a.ld(0, 3);   // R0 = score
    a.ldi(2, 31); a.ld(1, 2);   // R1 = high_score
    a.sub(1, 0);                // R1 = high - score (negative => score > high!)
    a.ldi(3, 128);
    a.and(3, 1);
    a.jz("spawn");
    a.st(2, 0);
    a.jmp("spawn");

    // --- RENDER 8x12 REAL-TRANSISTOR DISPLAY (`RAM[0..12] = board[0..12] | active_piece`) ---
    a.label("render");
    a.ldi(1, 0);                // dst = 0..11
    a.ldi(2, 12);               // src = 12..23
    a.label("copy_fb");
    a.ld(0, 2);
    a.st(1, 0);
    a.addi(1, 1);
    a.addi(2, 1);
    a.ldi(0, 12);
    a.sub(0, 1);
    a.jnz("copy_fb");

    // Overlay active piece onto `RAM[py]` and `RAM[py+1]`
    a.ldi(3, 24); a.ld(1, 3);   // R1 = px
    a.ldi(3, 25); a.ld(2, 3);   // R2 = py
    a.ldi(3, 26); a.ld(0, 3);   // shape_top
    a.shl(0, 1);
    a.ld(3, 2);
    a.or(0, 3);
    a.st(2, 0);

    a.addi(2, 1);
    a.ldi(3, 27); a.ld(0, 3);   // shape_bot
    a.shl(0, 1);
    a.ld(3, 2);
    a.or(0, 3);
    a.st(2, 0);

    a.jmp("frame_loop");
    a.finish()
}

/// REAL-TIME PLAYABLE GAME: **SILICON PONG**
/// Runs 100% on the real NMOS/PMOS transistors of `SiCore-8`!
///
/// Memory Map (`RAM[0..16]` — 128 real 7474 D-Flip-Flop memory bits):
/// - `RAM[0..=7]`: Live 8x8 Pixel Framebuffer (Row 0 = top, Row 7 = paddle row; bit 0 = col 0 .. bit 7 = col 7)
/// - `RAM[8]`  : `ball_x` (0..7)
/// - `RAM[9]`  : `ball_y` (0..7)
/// - `RAM[10]` : `vel_x` (1 or 255 = -1)
/// - `RAM[11]` : `vel_y` (1 or 255 = -1)
/// - `RAM[12]` : `paddle_x` (0..5, 3px paddle spans `paddle_x ..= paddle_x + 2`)
/// - `RAM[13]` : `score` (0..255)
/// - `RAM[14]` : `tick` (frame divider)
/// - `RAM[15]` : `high_score` (persisted across rounds!)
pub fn program_silicon_pong() -> Vec<u16> {
    let mut a = Assembler::new();

    // --- INIT ---
    a.label("init");
    a.ldi(3, 8);  a.ldi(0, 3); a.st(3, 0); // ball_x = 3
    a.ldi(3, 9);  a.ldi(0, 2); a.st(3, 0); // ball_y = 2
    a.ldi(3, 10); a.ldi(0, 1); a.st(3, 0); // vel_x = +1
    a.ldi(3, 11); a.ldi(0, 1); a.st(3, 0); // vel_y = +1
    a.ldi(3, 12); a.ldi(0, 2); a.st(3, 0); // paddle_x = 2
    a.ldi(3, 13); a.ldi(0, 0); a.st(3, 0); // score = 0
    a.ldi(3, 14); a.ldi(0, 0); a.st(3, 0); // tick = 0

    // --- MAIN FRAME LOOP ---
    a.label("frame_loop");
    a.input(0);                 // R0 = hardware buttons (io_in)
    a.ldi(1, BTN_RESET);
    a.and(1, 0);
    a.jnz("init");              // Reset game if BTN_RESET pressed

    // Check AI Auto-Pilot bit (BTN_AI_AUTO)
    a.ldi(1, BTN_AI_AUTO);
    a.and(1, 0);
    a.jnz("ai_steer");

    // Manual LEFT (bit 0)
    a.ldi(1, BTN_LEFT);
    a.and(1, 0);
    a.jz("chk_right");
    a.ldi(3, 12);
    a.ld(1, 3);                 // R1 = paddle_x
    a.addi(1, 0);               // test R1 == 0
    a.jz("chk_right");
    a.addi(1, 255);             // paddle_x - 1
    a.st(3, 1);

    // Manual RIGHT (bit 1)
    a.label("chk_right");
    a.input(0);
    a.ldi(1, BTN_RIGHT);
    a.and(1, 0);
    a.jz("after_input");
    a.ldi(3, 12);
    a.ld(1, 3);                 // R1 = paddle_x
    a.ldi(2, 5);
    a.sub(2, 1);                // 5 - paddle_x
    a.jz("after_input");
    a.addi(1, 1);               // paddle_x + 1
    a.st(3, 1);
    a.jmp("after_input");

    // Autonomous AI Auto-Pilot (tracks ball_x with paddle center = paddle_x + 1!)
    a.label("ai_steer");
    a.ldi(3, 8);  a.ld(0, 3);   // R0 = ball_x
    a.ldi(3, 12); a.ld(1, 3);   // R1 = paddle_x
    a.ldi(2, 1);
    a.add(2, 1);                // R2 = paddle_x + 1 (center)
    a.sub(0, 2);                // R0 = ball_x - center
    a.jz("after_input");        // already centered!
    a.ldi(2, 128);
    a.and(2, 0);                // check sign bit (negative => ball is to the left!)
    a.jnz("ai_left");
    // Move right if paddle_x < 5
    a.ldi(2, 5);
    a.sub(2, 1);
    a.jz("after_input");
    a.addi(1, 1);
    a.st(3, 1);
    a.jmp("after_input");

    a.label("ai_left");
    a.addi(1, 0);
    a.jz("after_input");
    a.addi(1, 255);
    a.st(3, 1);

    // --- BALL PHYSICS (updates every 2nd tick so paddle feels snappy!) ---
    a.label("after_input");
    a.ldi(3, 14);
    a.ld(0, 3);                 // R0 = tick
    a.addi(0, 1);
    a.st(3, 0);
    a.ldi(1, 1);
    a.and(1, 0);
    a.jnz("render");            // odd tick -> render immediately

    // Update ball_x = ball_x + vel_x
    a.ldi(3, 8);  a.ld(0, 3);   // R0 = ball_x
    a.ldi(2, 10); a.ld(1, 2);   // R1 = vel_x
    a.add(0, 1);                // R0 = new ball_x
    a.st(3, 0);
    // Wall bounce X == 0 -> vel_x = +1
    a.addi(0, 0);
    a.jnz("chk_x7");
    a.ldi(1, 1);
    a.st(2, 1);
    a.jmp("ball_y_step");
    a.label("chk_x7");
    a.ldi(1, 7);
    a.sub(1, 0);
    a.jnz("ball_y_step");
    a.ldi(1, 255);
    a.st(2, 1);

    // Update ball_y = ball_y + vel_y
    a.label("ball_y_step");
    a.ldi(3, 9);  a.ld(0, 3);   // R0 = ball_y
    a.ldi(2, 11); a.ld(1, 2);   // R1 = vel_y
    a.add(0, 1);                // R0 = new ball_y
    a.st(3, 0);

    // Top ceiling bounce: ball_y == 0 -> vel_y = +1
    a.addi(0, 0);
    a.jnz("chk_paddle");
    a.ldi(1, 1);
    a.st(2, 1);
    a.jmp("render");

    // Check paddle hit at ball_y == 6 while moving down (vel_y == 1)
    a.label("chk_paddle");
    a.ldi(1, 6);
    a.sub(1, 0);
    a.jnz("chk_miss");
    a.ld(1, 2);                 // R1 = vel_y (R2 still == 11)
    a.ldi(3, 1);
    a.sub(3, 1);
    a.jnz("chk_miss");

    // Compute d = ball_x - paddle_x
    a.ldi(3, 8);  a.ld(0, 3);   // R0 = ball_x
    a.ldi(3, 12); a.ld(1, 3);   // R1 = paddle_x
    a.sub(0, 1);                // R0 = d
    a.jz("hit_left");           // d == 0: left edge spin!
    a.addi(0, 255);             // d - 1
    a.jz("hit_center");         // d == 1: center hit!
    a.addi(0, 255);             // d - 2
    a.jz("hit_right");          // d == 2: right edge spin!
    a.jmp("chk_miss");

    a.label("hit_left");
    // Spin left unless already at x == 0
    a.ldi(3, 8); a.ld(0, 3);
    a.addi(0, 0);
    a.jz("hit_center");
    a.ldi(3, 10); a.ldi(0, 255); a.st(3, 0);
    a.jmp("hit_center");

    a.label("hit_right");
    // Spin right unless already at x == 7
    a.ldi(3, 8); a.ld(0, 3);
    a.ldi(1, 7); a.sub(1, 0);
    a.jz("hit_center");
    a.ldi(3, 10); a.ldi(0, 1); a.st(3, 0);

    a.label("hit_center");
    a.ldi(3, 11); a.ldi(0, 255); a.st(3, 0); // vel_y = -1 (bounce up!)
    // Increment score (RAM[13])
    a.ldi(3, 13); a.ld(0, 3);
    a.addi(0, 1);
    a.st(3, 0);
    // Update high_score (RAM[15]) if score > high_score
    a.ldi(2, 15); a.ld(1, 2);
    a.sub(1, 0);                // R1 = high_score - score (negative => score > high_score!)
    a.ldi(3, 128);
    a.and(3, 1);
    a.jz("render");
    a.st(2, 0);                 // RAM[15] = new high_score!
    a.jmp("render");

    // Missed paddle: ball_y == 7 -> reset ball & score (keep paddle_x & high_score!)
    a.label("chk_miss");
    a.ldi(3, 9); a.ld(0, 3);
    a.ldi(1, 7); a.sub(1, 0);
    a.jnz("render");
    a.ldi(3, 8);  a.ldi(0, 3); a.st(3, 0); // ball_x = 3
    a.ldi(3, 9);  a.ldi(0, 1); a.st(3, 0); // ball_y = 1
    a.ldi(3, 11); a.ldi(0, 1); a.st(3, 0); // vel_y = +1
    a.ldi(3, 13); a.ldi(0, 0); a.st(3, 0); // score = 0

    // --- RENDER 8x8 REAL-TRANSISTOR PIXEL FRAMEBUFFER (`RAM[0..8]`) ---
    a.label("render");
    a.ldi(0, 0);                // pixel clear value = 0
    a.ldi(1, 0);                // row = 0
    a.ldi(2, 7);                // clear rows 0..6
    a.label("clr_loop");
    a.st(1, 0);
    a.addi(1, 1);
    a.addi(2, 255);
    a.jnz("clr_loop");

    // Draw 3-pixel paddle on Row 7 using real CMOS Barrel Shifter (`SHL`): 0b111 << paddle_x
    a.ldi(0, 7);
    a.ldi(3, 12); a.ld(1, 3);   // R1 = paddle_x
    a.shl(0, 1);                // R0 = 7 << paddle_x
    a.ldi(2, 7);
    a.st(2, 0);                 // RAM[7] = paddle bitmap

    // Draw ball at (ball_x, ball_y): RAM[ball_y] |= (1 << ball_x)
    a.ldi(0, 1);
    a.ldi(3, 8); a.ld(1, 3);    // R1 = ball_x
    a.shl(0, 1);                // R0 = 1 << ball_x
    a.ldi(3, 9); a.ld(2, 3);    // R2 = ball_y
    a.ld(1, 2);                 // R1 = existing row pixels
    a.or(0, 1);                 // merge ball onto row
    a.st(2, 0);                 // write back to framebuffer flip-flops!

    a.jmp("frame_loop");
    a.finish()
}

/// Classic Demo 1: Fibonacci F(0)..F(13) stored into RAM[0..14].
pub fn program_fibonacci() -> Vec<u16> {
    let mut a = Assembler::new();
    a.ldi(0, 0);
    a.ldi(1, 1);
    a.ldi(2, 0);
    a.ldi(3, 14);
    a.label("loop");
    a.st(2, 0);
    a.add(0, 1);
    a.xor(0, 1);
    a.xor(1, 0);
    a.xor(0, 1);
    a.addi(2, 1);
    a.addi(3, 255);
    a.jnz("loop");
    a.halt();
    a.finish()
}

/// Classic Demo 2: Factorial 0!..5! (real CMOS Array Multiplier!) + RAM Sum -> RAM[15] = 154.
pub fn program_factorial_and_sum() -> Vec<u16> {
    let mut a = Assembler::new();
    a.ldi(0, 1);
    a.ldi(1, 0);
    a.st(1, 0);
    a.ldi(2, 5);
    a.label("fact");
    a.addi(1, 1);
    a.mul(0, 1);
    a.st(1, 0);
    a.addi(2, 255);
    a.jnz("fact");

    a.ldi(0, 0);
    a.ldi(1, 0);
    a.ldi(3, 6);
    a.label("sum");
    a.ld(2, 1);
    a.add(0, 2);
    a.addi(1, 1);
    a.addi(3, 255);
    a.jnz("sum");
    a.ldi(1, 15);
    a.st(1, 0);
    a.halt();
    a.finish()
}

/// Classic Demo 3: Collatz Conjecture (3n+1 / n/2) starting from `start_n`.
pub fn program_collatz(start_n: u8) -> Vec<u16> {
    let mut a = Assembler::new();
    a.ldi(1, start_n);
    a.ldi(0, 0);
    a.label("loop");
    a.st(0, 1);
    a.ldi(2, 1);
    a.sub(2, 1);
    a.jz("done");
    a.ldi(2, 1);
    a.and(2, 1);
    a.jnz("odd");
    a.ldi(2, 1);
    a.shr(1, 2);
    a.jmp("inc");
    a.label("odd");
    a.ldi(3, 3);
    a.mul(1, 3);
    a.addi(1, 1);
    a.label("inc");
    a.addi(0, 1);
    a.jmp("loop");
    a.label("done");
    a.halt();
    a.finish()
}
