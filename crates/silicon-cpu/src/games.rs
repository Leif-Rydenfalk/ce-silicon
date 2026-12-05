use crate::isa::Assembler;

/// Hardware button bitmasks on `io_in[7:0]` for Silicon Pong.
pub const BTN_LEFT: u8 = 1 << 0;
pub const BTN_RIGHT: u8 = 1 << 1;
pub const BTN_RESET: u8 = 1 << 2;
pub const BTN_AI_AUTO: u8 = 1 << 3;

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
