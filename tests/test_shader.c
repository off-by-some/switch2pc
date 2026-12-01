/*
 * The Maxwell shader interpreter against hand-assembled code. Encodings are
 * those of envytools' gm107 tables (see gpu_shader.c); every instruction
 * carries the PT guard (bits 18:16 = 7).
 */
#include <string.h>

#include "gpu_shader.h"
#include "test.h"

#define PT_GUARD  (7ull << 16)
#define D(r)      ((uint64_t)(r))
#define A(r)      ((uint64_t)(r) << 8)
#define B(r)      ((uint64_t)(r) << 20)
#define C(r)      ((uint64_t)(r) << 39)
#define RZ        255
#define OPC(hi16) ((uint64_t)(hi16) << 48)

static uint64_t imm20f(float x) {
    uint32_t v;
    memcpy(&v, &x, 4);
    uint32_t t = v >> 12; /* top 20 bits: [18:0] at bit 20, [19] at bit 56 */
    return ((uint64_t)(t & 0x7FFFF) << 20) | ((uint64_t)(t >> 19) << 56);
}

static uint64_t imm20i(int32_t x) {
    return ((uint64_t)((uint32_t)x & 0x7FFFF) << 20) | ((uint64_t)(((uint32_t)x >> 19) & 1) << 56);
}

/* Lay instructions out with a control word in front of every three. */
static uint32_t assemble(const uint64_t *insns, uint32_t n, uint64_t *code) {
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; i++) {
        if ((w & 3) == 0) {
            code[w++] = 0; /* control word */
        }
        code[w++] = insns[i];
    }
    return w;
}

static float fl(uint32_t v) {
    float x;
    memcpy(&x, &v, 4);
    return x;
}

TEST(shader_float_arithmetic) {
    const uint64_t insns[] = {
        OPC(0x0100) | PT_GUARD | D(1) | ((uint64_t)0x3f800000 << 20), /* mov32i r1, 1.0 */
        OPC(0x3858) | PT_GUARD | D(2) | A(1) | imm20f(2.0f),          /* fadd r2 = r1 + 2 */
        OPC(0x5c68) | PT_GUARD | D(3) | A(2) | B(2),                  /* fmul r3 = r2 * r2 */
        OPC(0x3280) | PT_GUARD | D(4) | A(3) | imm20f(0.5f) | C(1),   /* ffma r4 = r3*.5+r1 */
        OPC(0x5c58) | PT_GUARD | D(5) | A(4) | B(1) | (1ull << 45),   /* fadd r5 = r4 - r1 */
        OPC(0x5080) | PT_GUARD | D(6) | A(2) | (4ull << 20),          /* mufu rcp r6 = 1/r2 */
        OPC(0xeff0) | PT_GUARD | D(3) | A(RZ) | (0x80ull << 20) | (3ull << 47) |
            C(RZ),              /* st b128 */
        OPC(0xe300) | PT_GUARD, /* exit */
    };
    uint64_t code[16];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    ASSERT_TRUE(fl(e.out[0x80 / 4 + 0]) == 9.0f); /* r3 */
    ASSERT_TRUE(fl(e.out[0x80 / 4 + 1]) == 5.5f); /* r4 */
    ASSERT_TRUE(fl(e.out[0x80 / 4 + 2]) == 4.5f); /* r5 */
    ASSERT_TRUE(fl(e.out[0x80 / 4 + 3]) > 0.333f && fl(e.out[0x80 / 4 + 3]) < 0.334f);
}

TEST(shader_integer_loop_with_predicated_branch) {
    /* r5 = 0; do { r5 += 1 } while (r5 < 10); out[0x80] = r5 */
    const uint64_t insns[] = {
        OPC(0x0100) | PT_GUARD | D(5),                                         /* 0: mov32i r5, 0 */
        OPC(0x3810) | PT_GUARD | D(5) | A(5) | imm20i(1),                      /* 1: iadd r5 += 1 */
        OPC(0x3660) | PT_GUARD | (1ull << 49) | (1ull << 48) | (0ull << 3) | 7 /* p0 = r5 < 10 */
            | A(5) | imm20i(10) | (7ull << 39),
        0,                                                               /* 3: bra filled below */
        OPC(0xeff0) | PT_GUARD | D(5) | A(RZ) | (0x80ull << 20) | C(RZ), /* 4: st a[0x80] */
        OPC(0xe300) | PT_GUARD,                                          /* 5: exit */
    };
    uint64_t ins[6];
    memcpy(ins, insns, sizeof(ins));
    uint64_t code[16];
    /* Layout: words 0 ctrl, 1 i0, 2 i1, 3 i2, 4 ctrl, 5 i3 (bra), ...; target i1 at word 2. */
    int32_t off = (int32_t)(2 * 8) - (int32_t)(5 * 8 + 8);
    ins[3] = 0xe240000000000000ull | (0ull << 16) /* @p0 */ |
             ((uint64_t)((uint32_t)off & 0xFFFFFF) << 20);
    uint32_t n = assemble(ins, 6, code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    ASSERT_EQ(e.out[0x80 / 4], 10);
}

TEST(shader_attributes_and_constant_buffer) {
    static const uint32_t cb1[4] = {11, 22, 33, 44};
    const uint64_t insns[] = {
        OPC(0xefd8) | PT_GUARD | D(0) | A(RZ) | (0x2fcull << 20) | C(RZ), /* ld r0 = a[0x2fc] */
        OPC(0x3848) | PT_GUARD | D(7) | A(0) | imm20i(2),                 /* shl r7 = r0 << 2 */
        OPC(0xef90) | PT_GUARD | D(1) | A(7) | (4ull << 20) | (1ull << 36) |
            (4ull << 48),                                                /* c1[r7+4] */
        OPC(0xeff0) | PT_GUARD | D(1) | A(RZ) | (0x90ull << 20) | C(RZ), /* st a[0x90] = r1 */
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[16];
    uint32_t n = assemble(insns, 5, code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    e.in[0x2fc / 4] = 2; /* vertex id */
    e.cb[1] = (const uint8_t *)cb1;
    e.cb_size[1] = sizeof(cb1);
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    ASSERT_EQ(e.out[0x90 / 4], 44); /* c1[2*4 + 4] */
}

/* Compute: words from deko3d's sinewave kernel (S2R, ISCADD, IADD.CC/.X, STG) plus an
 * LDG; the buffer address sits in c0[0x140] as in deko3d's driver buffer, and its low
 * half overflows so the store needs the carry. */
static uint8_t g_global[0x100];

static void *test_mem(uint64_t va, uint32_t len) {
    uint64_t base = 0x200000000ull;
    return va >= base && va + len <= base + sizeof(g_global) ? g_global + (va - base) : NULL;
}

TEST(shader_compute_global_store_and_load) {
    static uint32_t cb0[0x150 / 4];
    cb0[0x140 / 4] = 0xFFFFFFF0u; /* buffer at 0x1_FFFFFFF0 */
    cb0[0x144 / 4] = 0x1;
    const uint64_t insns[] = {
        0xf0c8000002570000ull,                                      /* s2r r0 = ctaid.x */
        0xf0c8000002170001ull,                                      /* s2r r1 = tid.x */
        0x5c18028000170000ull,                                      /* iscadd r0 = r0<<5 + r1 */
        OPC(0x3848) | PT_GUARD | D(0) | A(0) | imm20i(2),           /* shl r0 <<= 2 */
        0x4c10800005070000ull,                                      /* iadd.cc r0 += c0[0x140] */
        0x4c1008000517ff01ull,                                      /* iadd.x r1 = c0[0x144] */
        OPC(0x0100) | PT_GUARD | D(8) | ((uint64_t)0xC0FFEE << 20), /* mov32i r8 */
        0xeedc200000470008ull,                                      /* stg.e [r0+4] = r8 */
        0xeed4200000470009ull,                                      /* ldg.e r9 = [r0+4] */
        OPC(0xeff0) | PT_GUARD | D(9) | A(RZ) | (0x80ull << 20) | C(RZ), /* st a[0x80] = r9 */
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[24];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    memset(g_global, 0, sizeof(g_global));
    e.cb[0] = (const uint8_t *)cb0;
    e.cb_size[0] = sizeof(cb0);
    e.mem = test_mem;
    e.ctaid[0] = 1;
    e.tid[0] = 2; /* index 34: 0xFFFFFFF0 + 136 carries into the high word */
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    uint32_t v;
    memcpy(&v, g_global + 0x78 + 4, 4); /* 0x2_00000078 + 4 */
    ASSERT_EQ(v, 0xC0FFEE);
    ASSERT_EQ(e.out[0x80 / 4], 0xC0FFEE);
}

/* The compiler multiplies 32-bit integers with three XMADs (words from deko3d's
 * tessellation shaders): r0 = r1 * r2 + r0 over 16-bit halves. */
static uint32_t run_xmad_sequence(uint32_t a, uint32_t b, uint32_t c) {
    const uint64_t insns[] = {
        0x5b00000000270100ull, /* xmad r0 = r1.lo * r2.lo + r0 */
        0x5b007fa800270102ull, /* xmad.mrg r2 = r1.lo * r2.hi + RZ, high half from r2.lo */
        0x5b30001800270100ull, /* xmad.psl.cbcc r0 = (r1.hi * r2.hi << 16) + r0 + (r2.lo << 16) */
        OPC(0xeff0) | PT_GUARD | D(0) | A(RZ) | (0x80ull << 20) | C(RZ),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[16];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    e.r[0] = c;
    e.r[1] = a;
    e.r[2] = b;
    uint64_t bad = 0;
    if (shader_run(code, n, &e, &bad) != 0) {
        return 0xDEAD0000u;
    }
    return e.out[0x80 / 4];
}

TEST(shader_xmad_sequence_is_a_32bit_multiply_add) {
    ASSERT_EQ(run_xmad_sequence(3, 7, 1), 22);
    ASSERT_EQ(run_xmad_sequence(0x12345, 0x6789A, 0x100), 0x12345u * 0x6789Au + 0x100u);
    ASSERT_EQ(run_xmad_sequence(0xFFFFFFFFu, 0xFFFFFFFFu, 0), 1); /* -1 * -1 */
    ASSERT_EQ(run_xmad_sequence(0x80000001u, 0x7FFFFFFFu, 0x55), 0x80000001u * 0x7FFFFFFFu + 0x55u);
    ASSERT_EQ(run_xmad_sequence(0, 0xABCDEF01u, 9), 9);
}

TEST(shader_xmad_immediate_and_modes) {
    const uint64_t insns[] = {
        /* xmad r3 = r1.lo * 0x1234 + r2 (16-bit immediate at [35:20]) */
        OPC(0x3600) | PT_GUARD | D(3) | A(1) | (0x1234ull << 20) | C(2),
        /* xmad.chi r4 = r1.hi * r2.lo + (r2 >> 16): A high half [53], mode 2 at [52:50] */
        OPC(0x5b00) | PT_GUARD | D(4) | A(1) | B(2) | C(2) | (1ull << 53) | (2ull << 50),
        /* xmad.clo s16 r5 = (int16)r1.lo * r2.lo + (r2 & 0xffff) */
        OPC(0x5b00) | PT_GUARD | D(5) | A(1) | B(2) | C(2) | (1ull << 48) | (1ull << 50),
        OPC(0xeff0) | PT_GUARD | D(3) | A(RZ) | (0x80ull << 20) | (2ull << 47) | C(RZ),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[16];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    e.r[1] = 0x0005FFFE; /* lo = -2 as s16, hi = 5 */
    e.r[2] = 0x00030007;
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    ASSERT_EQ(e.out[0x80 / 4], 0xFFFEu * 0x1234u + 0x00030007u);
    ASSERT_EQ(e.out[0x84 / 4], 5u * 7u + 3u);
    ASSERT_EQ(e.out[0x88 / 4], (uint32_t)(-2 * 7 + 7));
}

TEST(shader_bfe_extracts_fields) {
    const uint64_t insns[] = {
        0x3800000081070101ull, /* bfe u32 r1 = (r1 >> 16) & 0xff: immediate 0x810 */
        /* bfe (signed) r2 = r3[23:16]: the field's top bit sign-extends */
        OPC(0x3800) | PT_GUARD | D(2) | A(3) | imm20i(0x810) | (1ull << 48),
        /* bfe u32 r4 = r3 >> 28, width 8 clipped at bit 31 */
        OPC(0x3800) | PT_GUARD | D(4) | A(3) | imm20i(0x81C),
        /* bfe u32 r5 = r3 with width 0 */
        OPC(0x3800) | PT_GUARD | D(5) | A(3) | imm20i(0x004),
        /* bfe u32 r6 = (r1 >> r7[7:0]) & ((1 << r7[15:8]) - 1): register form, r1 is 0xAB now */
        OPC(0x5c00) | PT_GUARD | D(6) | A(1) | B(7),
        OPC(0xeff0) | PT_GUARD | D(1) | A(RZ) | (0x80ull << 20) | (3ull << 47) | C(RZ),
        OPC(0xeff0) | PT_GUARD | D(5) | A(RZ) | (0x90ull << 20) | (1ull << 47) | C(RZ),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[16];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    e.r[1] = 0x00AB1234;
    e.r[3] = 0xF0801234;
    e.r[7] = 0x0404; /* 4 bits from bit 4 */
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    ASSERT_EQ(e.out[0x80 / 4], 0xAB);        /* r1 */
    ASSERT_EQ(e.out[0x84 / 4], 0xFFFFFF80u); /* r2 */
    ASSERT_EQ(e.out[0x88 / 4], 0xF0801234u); /* r3, untouched */
    ASSERT_EQ(e.out[0x8c / 4], 0xF);         /* r4 */
    ASSERT_EQ(e.out[0x90 / 4], 0);           /* r5 */
    ASSERT_EQ(e.out[0x94 / 4], 0xA);         /* r6 */
}

/* A tessellation control shader's shape (words from deko3d's tess_simple_tcsh):
 * the invocation id names the input vertex whose position it copies to its own
 * output, and invocation 0 writes a tessellation level into the patch space. */
TEST(shader_tessellation_attributes) {
    const uint64_t insns[] = {
        0xf0c8000001170000ull, /* s2r r0 = invocation_id */
        0xf0c8000001d70001ull, /* s2r r1 = invocation_info */
        0x384700000ff70102ull, /* lop and r2 = r1 & 0xff */
        0x3800000081070101ull, /* bfe u32 r1 = r1[23:16] */
        0x5b00000000270100ull, /* r0 = r1 * r2 + r0 */
        0x5b007fa800270102ull,
        0x5b30001800270100ull,
        0xefd0000000070004ull, /* isberd r4 = p[r0] */
        0xefd982000707ff00ull, /* ld b128 r0 = a[0x70] of vertex r4 */
        0xeff1ff800707ff00ull, /* st b128 a[0x70] = r0 (own output) */
        0xefd982000807ff00ull, /* ld b128 r0 = a[0x80] of vertex r4 */
        0xeff1ff800807ff00ull, /* st b128 a[0x80] = r0 */
        OPC(0x0100) | PT_GUARD | D(5) | ((uint64_t)0x40a00000 << 20), /* mov32i r5 = 5.0 */
        0xeff07f808100ff05ull, /* @p0 st p b32 a[0x10] = r5 */
        0xefd881012f07ff00ull, /* ld o b64 r0 = a[0x2f0] r2 (tess coord, as the TES reads it) */
        OPC(0xeff0) | PT_GUARD | D(0) | A(RZ) | (0xa0ull << 20) | (1ull << 47) | C(RZ),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[32];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static uint32_t v0[SHADER_ATTR_WORDS], v1[SHADER_ATTR_WORDS], v2[SHADER_ATTR_WORDS];
    static uint32_t patch[SHADER_ATTR_WORDS];
    const uint32_t *verts[3] = {v0, v1, v2};
    for (uint32_t k = 0; k < SHADER_ATTR_WORDS; k++) {
        v0[k] = 0x1000 + k;
        v1[k] = 0x2000 + k;
        v2[k] = 0x3000 + k;
    }
    memset(patch, 0, sizeof(patch));
    for (uint32_t inv = 0; inv < 3; inv++) {
        static shader_env e;
        memset(&e, 0, sizeof(e));
        e.in_vertices = verts;
        e.num_in_vertices = 3;
        e.patch = patch;
        e.invocation_id = inv;
        e.p[0] = inv == 0; /* the shader's isetp on the invocation id */
        e.out[0x2f0 / 4] = 0x11;
        e.out[0x2f4 / 4] = 0x22;
        uint64_t bad = 0;
        ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
        for (uint32_t k = 0; k < 4; k++) {
            ASSERT_EQ(e.out[0x70 / 4 + k], verts[inv][0x70 / 4 + k]);
            ASSERT_EQ(e.out[0x80 / 4 + k], verts[inv][0x80 / 4 + k]);
        }
        ASSERT_EQ(e.out[0xa0 / 4], 0x11);
        ASSERT_EQ(e.out[0xa4 / 4], 0x22);
    }
    ASSERT_EQ(patch[0x10 / 4], 0x40a00000);
    ASSERT_EQ(patch[0], 0);
}

/* Groups packed as 2x2 quads give TEX the coordinate derivatives across the quad:
 * with u = a*x + b*y over the quad's pixels, dudx = a and dudy = b for every lane;
 * a group not packed as quads has none. */
static shader_tex_coord g_coords[SHADER_LANES];
static uint32_t g_ncoords;

static void record_tex(void *user, uint32_t index, const shader_tex_coord *c, float out[4]) {
    (void)user;
    (void)index;
    if (g_ncoords < SHADER_LANES) {
        g_coords[g_ncoords++] = *c;
    }
    out[0] = out[1] = out[2] = out[3] = 0.0f;
}

/* uam's words for texture 0x1a4 (deko3d's binding 0): the LOD mode lives in
 * [57:55], and [39:37] holds a piece of the index (2 here). */
#define TEX_IMPLICIT 0xc0781a47a0470000ull /* textureOffset */
#define TEX_LZ       0xc0f81a47a0870404ull /* textureLodOffset(.., 0.0, ..) */
#define TEX_LB       0xc1781a47a0470000ull /* textureOffset with a bias */
#define TEX_LL       0xc1f81a47a0470000ull /* textureLodOffset(.., 2.0, ..) */

TEST(shader_tex_lod_mode_from_uam_words) {
    static const uint64_t words[4] = {TEX_IMPLICIT, TEX_LZ, TEX_LB, TEX_LL};
    static const int modes[4] = {SHADER_LOD_IMPLICIT, SHADER_LOD_ZERO, SHADER_LOD_BIAS,
                                 SHADER_LOD_EXPLICIT};
    static const int quads[4] = {1, 0, 1, 0};
    for (int k = 0; k < 4; k++) {
        const uint64_t insns[] = {words[k], OPC(0xe300) | PT_GUARD};
        uint64_t code[8];
        uint32_t n = assemble(insns, 2, code);
        shader_prog *prog = shader_prog_get(code, n);
        ASSERT_TRUE(prog != NULL);
        ASSERT_EQ(shader_prog_needs_quads(prog), quads[k]);
        static shader_env e;
        memset(&e, 0, sizeof(e));
        e.tex = record_tex;
        g_ncoords = 0;
        uint64_t bad = 0;
        ASSERT_EQ(shader_exec(prog, &e, &bad), 0);
        ASSERT_EQ(g_ncoords, 1);
        ASSERT_EQ(g_coords[0].lod_mode, modes[k]);
        shader_prog_release(prog);
    }
}

TEST(shader_group_quads_give_texture_derivatives) {
    const uint64_t insns[] = {
        /* tex r4.. = texture 0x1a4 at (r0, r1), implicit lod ([57:55] = 0), mask rgba */
        OPC(0xc038) | PT_GUARD | D(4) | A(0) | (0xFull << 31) | (0x1a4ull << 36),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[8];
    uint32_t n = assemble(insns, 2, code);
    shader_prog *prog = shader_prog_get(code, n);
    ASSERT_TRUE(prog != NULL);
    ASSERT_EQ(shader_prog_needs_quads(prog), 1);
    static shader_env e;
    static shader_group g;
    memset(&e, 0, sizeof(e));
    memset(&g, 0, sizeof(g));
    e.tex = record_tex;
    const float a = 0.25f, b = -0.5f;
    for (uint32_t l = 0; l < SHADER_LANES; l++) {
        float x = (float)(l & 1) + (float)(l / 4) * 2.0f, y = (float)((l >> 1) & 1);
        float u = a * x + b * y, v = 2.0f * a * x - b * y;
        memcpy(&g.r[0][l], &u, 4);
        memcpy(&g.r[1][l], &v, 4);
    }
    g.quads = 1;
    g_ncoords = 0;
    uint64_t bad = 0;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xFF, &e, &bad), 0);
    ASSERT_EQ(g_ncoords, SHADER_LANES);
    for (uint32_t l = 0; l < SHADER_LANES; l++) {
        ASSERT_EQ(g_coords[l].has_grad, 1);
        ASSERT_TRUE(g_coords[l].dudx == a && g_coords[l].dudy == b);
        ASSERT_TRUE(g_coords[l].dvdx == 2.0f * a && g_coords[l].dvdy == -b);
        ASSERT_EQ(g_coords[l].lod_mode, SHADER_LOD_IMPLICIT);
    }
    /* covered pixels packed one by one: no quad, no derivatives */
    g.quads = 0;
    g_ncoords = 0;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xFF, &e, &bad), 0);
    for (uint32_t l = 0; l < SHADER_LANES; l++) {
        ASSERT_EQ(g_coords[l].has_grad, 0);
    }
    /* a quad with a lane gone (divergence) has none either */
    g.quads = 1;
    g_ncoords = 0;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xF7, &e, &bad), 0);
    ASSERT_EQ(g_coords[0].has_grad, 0); /* lanes 0-2 of the broken quad */
    ASSERT_EQ(g_coords[3].has_grad, 1); /* the whole second quad */
    shader_prog_release(prog);
    /* .LZ needs no quads */
    const uint64_t lz[] = {OPC(0xc038) | PT_GUARD | D(4) | A(0) | (0xFull << 31) |
                               (0x1a4ull << 36) | (1ull << 55),
                           OPC(0xe300) | PT_GUARD};
    n = assemble(lz, 2, code);
    prog = shader_prog_get(code, n);
    ASSERT_TRUE(prog != NULL);
    ASSERT_EQ(shader_prog_needs_quads(prog), 0);
    shader_prog_release(prog);
}

/* Helper lanes (uncovered pixels of a quad) run the shader but store nothing:
 * their addresses are extrapolated. An unmapped load gives them zeros. */
TEST(shader_helper_lanes_do_not_store) {
    static uint32_t cb0[0x150 / 4];
    cb0[0x140 / 4] = 0; /* the buffer at 0x2_00000000: r0 holds each lane's offset */
    cb0[0x144 / 4] = 0x2;
    const uint64_t insns[] = {
        0x4c10800005070000ull,                                    /* iadd.cc r0 += c0[0x140] */
        0x4c1008000517ff01ull,                                    /* iadd.x r1 = c0[0x144] */
        OPC(0x0100) | PT_GUARD | D(8) | ((uint64_t)0xBEEF << 20), /* mov32i r8 */
        0xeedc200000070008ull,                                    /* stg.e [r0] = r8 */
        0xeed4200000070009ull,                                    /* ldg.e r9 = [r0] */
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[16];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    shader_prog *prog = shader_prog_get(code, n);
    ASSERT_TRUE(prog != NULL);
    static shader_env e;
    static shader_group g;
    memset(&e, 0, sizeof(e));
    memset(&g, 0, sizeof(g));
    memset(g_global, 0, sizeof(g_global));
    e.cb[0] = (const uint8_t *)cb0;
    e.cb_size[0] = sizeof(cb0);
    e.mem = test_mem;
    /* lane l stores at word l; lanes 1, 3 and 5 are helpers, and 5 points past the buffer */
    g.helper = (1u << 1) | (1u << 3) | (1u << 5);
    for (uint32_t l = 0; l < SHADER_LANES; l++) {
        g.r[0][l] = l == 5 ? 0x1000 : 4 * l;
    }
    uint64_t bad = 0;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xFF, &e, &bad), 0);
    for (uint32_t l = 0; l < SHADER_LANES; l++) {
        uint32_t v;
        memcpy(&v, g_global + 4 * l, 4);
        ASSERT_EQ(v, (g.helper >> l) & 1 ? 0u : 0xBEEFu);
        ASSERT_EQ(g.r[9][l], (g.helper >> l) & 1 ? 0u : 0xBEEFu); /* nothing stored, or zeros */
    }
    /* the same unmapped address on a covered lane stops the group */
    g.helper = 0;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xFF, &e, &bad), -1);
    shader_prog_release(prog);
}

/* ISET is ISETP's comparison written to a register (all ones, or 1.0 with .BF);
 * the compiler's != 0 and < 0 tests come out this way. */
TEST(shader_iset_writes_comparisons) {
    const uint64_t insns[] = {
        /* iset.lt.u32 r4 = r1 < r2: condition [51:49], PT combined by AND */
        OPC(0x5b50) | PT_GUARD | D(4) | A(1) | B(2) | (1ull << 49) | (7ull << 39),
        /* iset.bf.lt.s32 r5 = r3 < r1 as 1.0: signed [48], .BF [44] */
        OPC(0x5b50) | PT_GUARD | D(5) | A(3) | B(1) | (1ull << 49) | (1ull << 48) | (1ull << 44) |
            (7ull << 39),
        /* iset.lt.u32 r6 = r3 < r1, unsigned: false */
        OPC(0x5b50) | PT_GUARD | D(6) | A(3) | B(1) | (1ull << 49) | (7ull << 39),
        /* iset.ne.u32 r7 = r1 != 5, immediate form: false */
        OPC(0x3650) | PT_GUARD | D(7) | A(1) | imm20i(5) | (5ull << 49) | (7ull << 39),
        /* iset.ne.or r8 = (r1 != r1) || !p0: the predicate decides */
        OPC(0x5b50) | PT_GUARD | D(8) | A(1) | B(1) | (5ull << 49) | (1ull << 45) | (1ull << 42),
        OPC(0xeff0) | PT_GUARD | D(4) | A(RZ) | (0x80ull << 20) | (3ull << 47) | C(RZ),
        OPC(0xeff0) | PT_GUARD | D(8) | A(RZ) | (0x90ull << 20) | C(RZ),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[16];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    e.r[1] = 5;
    e.r[2] = 7;
    e.r[3] = 0xFFFFFFFFu; /* -1 */
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    ASSERT_EQ(e.out[0x80 / 4], 0xFFFFFFFFu);
    ASSERT_EQ(e.out[0x84 / 4], 0x3F800000u);
    ASSERT_EQ(e.out[0x88 / 4], 0u);
    ASSERT_EQ(e.out[0x8c / 4], 0u);
    ASSERT_EQ(e.out[0x90 / 4], 0xFFFFFFFFu);
}

/* IMAD multiplies over the full 64-bit product: the low word, or with .HI the
 * high word that the compiler's division by a constant uses. */
TEST(shader_imad_low_and_high_words) {
    static uint32_t cb0[4] = {0, 0, 40, 0};
    const uint64_t insns[] = {
        /* imad.u32 r6 = r1 * r2 + r3 */
        OPC(0x5a00) | PT_GUARD | D(6) | A(1) | B(2) | C(3),
        /* imad.hi.u32 r7 = (r1 * r2) >> 32 + r3: .HI [54] */
        OPC(0x5a00) | PT_GUARD | D(7) | A(1) | B(2) | C(3) | (1ull << 54),
        /* imad.hi.s32.s32 r8 = (-10 * 3) >> 32: A signed [48], B signed [53] */
        OPC(0x5a00) | PT_GUARD | D(8) | A(4) | B(5) | C(RZ) | (1ull << 54) | (1ull << 53) |
            (1ull << 48),
        /* imad.s32.s32 r9 = r4 * 7 + r5, immediate B */
        OPC(0x3400) | PT_GUARD | D(9) | A(4) | imm20i(7) | C(5) | (1ull << 53) | (1ull << 48),
        /* imad.u32 r10 = r1 * r5 + c0[8]: B is register [46:39], C the constant */
        OPC(0x5200) | PT_GUARD | D(10) | A(1) | C(5) | (2ull << 20),
        OPC(0xeff0) | PT_GUARD | D(6) | A(RZ) | (0x80ull << 20) | (3ull << 47) | C(RZ),
        OPC(0xeff0) | PT_GUARD | D(10) | A(RZ) | (0x90ull << 20) | C(RZ),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[16];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    e.cb[0] = (const uint8_t *)cb0;
    e.cb_size[0] = sizeof(cb0);
    e.r[1] = 0x12345678u;
    e.r[2] = 0x9ABCDEF0u;
    e.r[3] = 0x100;
    e.r[4] = 0xFFFFFFF6u; /* -10 */
    e.r[5] = 3;
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    uint64_t prod = 0x12345678ull * 0x9ABCDEF0ull;
    ASSERT_EQ(e.out[0x80 / 4], (uint32_t)prod + 0x100u);
    ASSERT_EQ(e.out[0x84 / 4], (uint32_t)(prod >> 32) + 0x100u);
    ASSERT_EQ(e.out[0x88 / 4], 0xFFFFFFFFu); /* -30 >> 32 */
    ASSERT_EQ(e.out[0x8c / 4], (uint32_t)(-70 + 3));
    ASSERT_EQ(e.out[0x90 / 4], 0x12345678u * 3u + 40u);
}

/* I2I reads B as the source type from a chosen byte and writes the destination
 * type, wrapping or (with .SAT) clamping. */
TEST(shader_i2i_converts_integer_types) {
    const uint64_t insns[] = {
        /* i2i.s32.s32 r6 = |r4|: destination [9:8] + [12], source [11:10] + [13], .ABS [49] */
        OPC(0x5ce0) | PT_GUARD | D(6) | B(4) | (2ull << 8) | (1ull << 12) | (2ull << 10) |
            (1ull << 13) | (1ull << 49),
        /* i2i.u32.u8 r7 = byte 2 of r1: selector [42:41] */
        OPC(0x5ce0) | PT_GUARD | D(7) | B(1) | (2ull << 8) | (2ull << 41),
        /* i2i.s32.s8 r8 = (int8)r9 */
        OPC(0x5ce0) | PT_GUARD | D(8) | B(9) | (2ull << 8) | (1ull << 12) | (1ull << 13),
        /* i2i.sat.u8.s32 r10 = clamp(r4) to [0, 255]: .SAT [50] */
        OPC(0x5ce0) | PT_GUARD | D(10) | B(4) | (2ull << 10) | (1ull << 13) | (1ull << 50),
        /* i2i.sat.u8.u32 r11 = clamp(r12) */
        OPC(0x5ce0) | PT_GUARD | D(11) | B(12) | (2ull << 10) | (1ull << 50),
        /* i2i.s32.s32 r12 = -r5: .NEG [45] */
        OPC(0x5ce0) | PT_GUARD | D(12) | B(5) | (2ull << 8) | (1ull << 12) | (2ull << 10) |
            (1ull << 13) | (1ull << 45),
        /* i2i.u16.u32 r13 = r1 wrapped to 16 bits */
        OPC(0x5ce0) | PT_GUARD | D(13) | B(1) | (1ull << 8) | (2ull << 10),
        OPC(0xeff0) | PT_GUARD | D(6) | A(RZ) | (0x80ull << 20) | (3ull << 47) | C(RZ),
        OPC(0xeff0) | PT_GUARD | D(10) | A(RZ) | (0x90ull << 20) | (3ull << 47) | C(RZ),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[20];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    e.r[1] = 0x00AB1234u;
    e.r[4] = 0xFFFFFFF6u; /* -10 */
    e.r[5] = 3;
    e.r[9] = 0x80;
    e.r[12] = 300;
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    ASSERT_EQ(e.out[0x80 / 4], 10u);
    ASSERT_EQ(e.out[0x84 / 4], 0xABu);
    ASSERT_EQ(e.out[0x88 / 4], 0xFFFFFF80u);
    ASSERT_EQ(e.out[0x8c / 4], 0x80u); /* r9, the source, unchanged */
    ASSERT_EQ(e.out[0x90 / 4], 0u);    /* -10 clamped */
    ASSERT_EQ(e.out[0x94 / 4], 255u);  /* 300 clamped */
    ASSERT_EQ(e.out[0x98 / 4], (uint32_t)-3);
    ASSERT_EQ(e.out[0x9c / 4], 0x1234u);
}

/* The condition-code forms need state this interpreter does not keep: they are
 * reported, not run wrong. */
TEST(shader_condition_code_forms_are_reported) {
    const uint64_t forms[] = {
        OPC(0x5b50) | PT_GUARD | D(1) | A(1) | B(2) | (1ull << 43) | (7ull << 39), /* iset.x */
        OPC(0x5a00) | PT_GUARD | D(1) | A(1) | B(2) | C(3) | (1ull << 49),         /* imad.x */
        OPC(0x5ce0) | PT_GUARD | D(1) | B(2) | (2ull << 8) | (2ull << 10) | (1ull << 47), /* i2i.cc */
        OPC(0xe330) | PT_GUARD | 0x2, /* kil.eq: a condition-code test */
    };
    for (uint32_t k = 0; k < sizeof(forms) / sizeof(forms[0]); k++) {
        const uint64_t insns[] = {forms[k], OPC(0xe300) | PT_GUARD};
        uint64_t code[8];
        uint32_t n = assemble(insns, 2, code);
        static shader_env e;
        memset(&e, 0, sizeof(e));
        uint64_t bad = 0;
        ASSERT_EQ(shader_run(code, n, &e, &bad), -1);
        ASSERT_TRUE(bad == forms[k]);
    }
}

/* KIL ends a fragment as discarded; a lane whose predicate is false carries on. */
TEST(shader_kil_discards_fragments) {
    const uint64_t insns[] = {
        OPC(0xe330) | (0ull << 16) | 0xF,                         /* @p0 kil.t */
        OPC(0x0100) | PT_GUARD | D(8) | ((uint64_t)0xBEEF << 20), /* mov32i r8 */
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[8];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    e.p[0] = 1;
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    ASSERT_EQ(e.killed, 1);
    ASSERT_EQ(e.r[8], 0u);

    shader_prog *prog = shader_prog_get(code, n);
    ASSERT_TRUE(prog != NULL);
    static shader_group g;
    memset(&e, 0, sizeof(e));
    memset(&g, 0, sizeof(g));
    g.p[0] = 0xA5; /* lanes 0, 2, 5 and 7 discard */
    ASSERT_EQ(shader_exec_group(prog, &g, 0xFF, &e, &bad), 0);
    ASSERT_EQ(g.killed, 0xA5u);
    for (uint32_t l = 0; l < SHADER_LANES; l++) {
        ASSERT_EQ(g.r[8][l], (0xA5u >> l) & 1 ? 0u : 0xBEEFu);
    }
    shader_prog_release(prog);
}

/* uam leaves [19:16] of PBK zero; PBK has no guard, so it must push even while p0
 * is false, or the loop's BRK has nowhere to go (words laid out by assemble():
 * control words at 0, 4 and 8). */
TEST(shader_pbk_has_no_guard) {
    const uint64_t insns[] = {
        OPC(0xe2a0) | ((uint64_t)((7 - 1 - 1) * 8) << 20),               /* 1: pbk -> 7 */
        OPC(0x3810) | PT_GUARD | D(1) | A(1) | imm20i(1),                /* 2: iadd r1 += 1 */
        OPC(0x3660) | PT_GUARD | (6ull << 49) | (1ull << 48) | A(1) | imm20i(3) | (7ull << 39) | 7,
        /* 3: isetp.ge.s32 p0 = r1 >= 3 */
        OPC(0xe340) | 0xF,                                               /* 5: @p0 brk */
        OPC(0xe240) | PT_GUARD | ((uint64_t)((2 - 6 - 1) * 8 & 0xFFFFFF) << 20), /* 6: bra 2 */
        OPC(0xeff0) | PT_GUARD | D(1) | A(RZ) | (0x80ull << 20) | C(RZ), /* 7: store r1 */
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[16];
    uint32_t n = assemble(insns, sizeof(insns) / sizeof(insns[0]), code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), 0);
    ASSERT_EQ(e.out[0x80 / 4], 3u);

    shader_prog *prog = shader_prog_get(code, n);
    ASSERT_TRUE(prog != NULL);
    static shader_group g;
    memset(&e, 0, sizeof(e));
    memset(&g, 0, sizeof(g));
    ASSERT_EQ(shader_exec_group(prog, &g, 0xFF, &e, &bad), 0);
    for (uint32_t l = 0; l < SHADER_LANES; l++) {
        ASSERT_EQ(g.r[1][l], 3u);
    }
    shader_prog_release(prog);
}

/* Compare lane-local results for all implemented operand layouts. Distinct
 * inputs, active masks and guards catch incorrect lane selection, operand
 * decoding and destination writes. This is interpreter parity, not an ISA
 * oracle: the existing scalar tests provide independent expected results. */
TEST(shader_integer_group_matches_scalar) {
    static const uint32_t cb1[] = {0, 0, 7, 0};
    const uint64_t cb = (1ull << 34) | (2ull << 20); /* c1[8] */
    const uint64_t eq = (2ull << 49) | C(7);
    const uint64_t cvt = (2ull << 8) | (2ull << 10);
    const uint64_t forms[] = {
        OPC(0x5b50) | A(1) | B(2) | eq,
        OPC(0x4b50) | A(1) | cb | eq,
        OPC(0x3650) | A(1) | imm20i(-1) | eq,
        OPC(0x5b50) | A(1) | B(2) | (1ull << 49) | (1ull << 48) |
            (1ull << 44) | (2ull << 45) | C(1) | (1ull << 42),
        OPC(0x5a00) | A(1) | B(2) | C(3),
        OPC(0x4a00) | A(1) | cb | C(3),
        OPC(0x5200) | A(1) | C(2) | cb,
        OPC(0x3400) | A(1) | imm20i(-7) | C(3),
        OPC(0x5a00) | A(1) | B(2) | C(RZ) | (1ull << 54) | (1ull << 48),
        OPC(0x5ce0) | B(1) | cvt,
        OPC(0x4ce0) | cb | cvt,
        OPC(0x38e0) | imm20i(-7) | cvt,
        OPC(0x5ce0) | B(1) | (2ull << 8) | (2ull << 41), /* U32.U8 */
        OPC(0x5ce0) | B(1) | (2ull << 8) | (1ull << 12) | (1ull << 13),
        OPC(0x5ce0) | B(1) | (2ull << 10) | (1ull << 13) | (1ull << 50),
    };
    static const uint32_t inputs[] = {
        0, 7, 0xffffffffu, 0x80000000u, 0x7fffffffu, 0x00ab1234u, 300, 0x80,
    };
    const uint32_t active = 0xef;
    const uint32_t guards[] = {7, 0, 8}; /* PT, P0, !P0 */
    for (uint32_t k = 0; k < sizeof(forms) / sizeof(forms[0]); k++) {
        for (uint32_t j = 0; j < sizeof(guards) / sizeof(guards[0]); j++) {
            const uint64_t insns[] = {
                forms[k] | D(20) | ((uint64_t)guards[j] << 16),
                OPC(0xe300) | PT_GUARD,
            };
            uint64_t code[8];
            uint32_t n = assemble(insns, 2, code);
            shader_prog *prog = shader_prog_get(code, n);
            ASSERT_TRUE(prog != NULL);
            static shader_env e;
            static shader_group g;
            memset(&e, 0, sizeof(e));
            memset(&g, 0, sizeof(g));
            e.cb[1] = (const uint8_t *)cb1;
            e.cb_size[1] = sizeof(cb1);
            g.p[0] = 0xa5;
            g.p[1] = 0x3c;
            for (uint32_t l = 0; l < SHADER_LANES; l++) {
                g.r[1][l] = inputs[l % 8];
                g.r[2][l] = inputs[(l + 3) % 8];
                g.r[3][l] = 17 + l;
                g.r[20][l] = 0xdead0000u + l;
            }
            uint64_t bad = 0;
            ASSERT_EQ(shader_exec_group(prog, &g, active, &e, &bad), 0);
            for (uint32_t l = 0; l < SHADER_LANES; l++) {
                const uint32_t enabled = (active >> l) & 1;
                const uint32_t p0 = (0xa5u >> l) & 1;
                const uint32_t writes = enabled && (guards[j] == 7 ||
                    (guards[j] == 0 ? p0 : !p0));
                if (!writes) {
                    ASSERT_EQ(g.r[20][l], 0xdead0000u + l);
                }
                if (!enabled) {
                    continue;
                }
                memset(&e, 0, sizeof(e));
                e.cb[1] = (const uint8_t *)cb1;
                e.cb_size[1] = sizeof(cb1);
                e.r[1] = inputs[l % 8];
                e.r[2] = inputs[(l + 3) % 8];
                e.r[3] = 17 + l;
                e.r[20] = 0xdead0000u + l;
                e.p[0] = (uint8_t)p0;
                e.p[1] = (uint8_t)((0x3cu >> l) & 1);
                ASSERT_EQ(shader_exec(prog, &e, &bad), 0);
                ASSERT_EQ(g.r[20][l], e.r[20]);
            }
            shader_prog_release(prog);
        }
    }
}

/* A texture sample following these instructions must still see both quads.
 * Scalar fallback can produce identical arithmetic but loses derivatives. */
TEST(shader_integer_group_preserves_texture_derivatives) {
    const uint64_t forms[] = {
        OPC(0x5b50) | A(10) | B(11) | (2ull << 49) | C(7),
        OPC(0x5a00) | A(10) | B(11) | C(12),
        OPC(0x5ce0) | B(10) | (2ull << 8) | (2ull << 10),
    };
    for (uint32_t k = 0; k < sizeof(forms) / sizeof(forms[0]); k++) {
        const uint64_t insns[] = {
            forms[k] | D(20) | PT_GUARD,
            OPC(0xc038) | PT_GUARD | D(4) | A(0) | (0xFull << 31) | (0x1a4ull << 36),
            OPC(0xe300) | PT_GUARD,
        };
        uint64_t code[8];
        uint32_t n = assemble(insns, 3, code);
        shader_prog *prog = shader_prog_get(code, n);
        ASSERT_TRUE(prog != NULL);
        ASSERT_EQ(shader_prog_needs_quads(prog), 1);
        static shader_env e;
        static shader_group g;
        memset(&e, 0, sizeof(e));
        memset(&g, 0, sizeof(g));
        e.tex = record_tex;
        g.quads = 1;
        for (uint32_t l = 0; l < SHADER_LANES; l++) {
            float u = 0.25f * (float)(l & 1) - 0.5f * (float)((l >> 1) & 1);
            float v = 0.5f * (float)(l & 1) + 0.5f * (float)((l >> 1) & 1);
            memcpy(&g.r[0][l], &u, 4);
            memcpy(&g.r[1][l], &v, 4);
            g.r[10][l] = l + 3;
            g.r[11][l] = 7;
            g.r[12][l] = 1;
        }
        g_ncoords = 0;
        uint64_t bad = 0;
        ASSERT_EQ(shader_exec_group(prog, &g, 0xff, &e, &bad), 0);
        ASSERT_EQ(g_ncoords, SHADER_LANES);
        for (uint32_t l = 0; l < SHADER_LANES; l++) {
            ASSERT_EQ(g_coords[l].has_grad, 1);
            ASSERT_EQ(g_coords[l].lod_mode, SHADER_LOD_IMPLICIT);
            ASSERT_TRUE(g_coords[l].dudx == 0.25f && g_coords[l].dudy == -0.5f);
            ASSERT_TRUE(g_coords[l].dvdx == 0.5f && g_coords[l].dvdy == 0.5f);
        }
        shader_prog_release(prog);
    }
}

/* Reuse the same environment/group, without memset between invocations. */
TEST(shader_killed_state_is_per_invocation) {
    const uint64_t insns[] = {
        OPC(0xe330) | 0xf, /* @p0 KIL.T */
        OPC(0x0100) | PT_GUARD | D(8) | (0x1234ull << 20),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[8];
    uint32_t n = assemble(insns, 3, code);
    shader_prog *prog = shader_prog_get(code, n);
    ASSERT_TRUE(prog != NULL);
    static shader_env e;
    static shader_group g;
    memset(&e, 0, sizeof(e));
    memset(&g, 0, sizeof(g));
    uint64_t bad = 0;
    e.p[0] = 1;
    ASSERT_EQ(shader_exec(prog, &e, &bad), 0);
    ASSERT_EQ(e.killed, 1);
    e.p[0] = 0;
    ASSERT_EQ(shader_exec(prog, &e, &bad), 0);
    ASSERT_EQ(e.killed, 0);
    ASSERT_EQ(e.r[8], 0x1234u);
    g.p[0] = 0xff;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xff, &e, &bad), 0);
    ASSERT_EQ(g.killed, 0xffu);
    ASSERT_EQ(shader_exec_group(prog, &g, 0, &e, &bad), 0);
    ASSERT_EQ(g.killed, 0u);
    g.p[0] = 0x55;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xff, &e, &bad), 0);
    ASSERT_EQ(g.killed, 0x55u);
    g.p[0] = 0xaa;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xff, &e, &bad), 0);
    ASSERT_EQ(g.killed, 0xaau);
    g.p[0] = 0;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xff, &e, &bad), 0);
    ASSERT_EQ(g.killed, 0u);
    for (uint32_t l = 0; l < SHADER_LANES; l++) {
        ASSERT_EQ(g.r[8][l], 0x1234u);
    }
    shader_prog_release(prog);
}

/* Kills before and after a divergent branch must be combined, not replaced.
 * BRA targets the following instruction; the split still exercises fallback. */
TEST(shader_killed_state_survives_scalar_fallback) {
    const uint64_t insns[] = {
        OPC(0xe330) | 0xf,                    /* @p0 KIL.T, word 1 */
        OPC(0xe240) | (1ull << 16),           /* @p1 BRA +0, word 2 -> 3 */
        OPC(0xe330) | (2ull << 16) | 0xf,    /* @p2 KIL.T, word 3 */
        OPC(0x0100) | PT_GUARD | D(8) | (0x5678ull << 20),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[8];
    uint32_t n = assemble(insns, 5, code);
    shader_prog *prog = shader_prog_get(code, n);
    ASSERT_TRUE(prog != NULL);
    static shader_env e;
    static shader_group g;
    memset(&e, 0, sizeof(e));
    memset(&g, 0, sizeof(g));
    g.p[0] = 0x01;
    g.p[1] = 0x04;
    g.p[2] = 0x10;
    e.killed = 1; /* template state must not leak into surviving lanes */
    uint64_t bad = 0;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xff, &e, &bad), 0);
    ASSERT_EQ(g.killed, 0x11u);
    for (uint32_t l = 0; l < SHADER_LANES; l++) {
        ASSERT_EQ(g.r[8][l], ((0x11u >> l) & 1) ? 0u : 0x5678u);
    }
    shader_prog_release(prog);
}

/* A discarded lane must not erase gradients of a separate, intact quad.
 * No assertion about native Maxwell derivatives in the damaged quad. */
TEST(shader_kil_preserves_other_quad_derivatives) {
    const uint64_t insns[] = {
        OPC(0xe330) | 0xf,
        OPC(0xc038) | PT_GUARD | D(4) | A(0) | (0xFull << 31) | (0x1a4ull << 36),
        OPC(0xe300) | PT_GUARD,
    };
    uint64_t code[8];
    uint32_t n = assemble(insns, 3, code);
    shader_prog *prog = shader_prog_get(code, n);
    ASSERT_TRUE(prog != NULL);
    static shader_env e;
    static shader_group g;
    memset(&e, 0, sizeof(e));
    memset(&g, 0, sizeof(g));
    e.tex = record_tex;
    g.quads = 1;
    g.p[0] = 0x01;
    for (uint32_t l = 0; l < SHADER_LANES; l++) {
        float u = (float)(l & 1) * 0.25f;
        float v = (float)((l >> 1) & 1) * 0.5f;
        memcpy(&g.r[0][l], &u, 4);
        memcpy(&g.r[1][l], &v, 4);
    }
    uint64_t bad = 0;
    g_ncoords = 0;
    ASSERT_EQ(shader_exec_group(prog, &g, 0xff, &e, &bad), 0);
    ASSERT_EQ(g.killed, 1u);
    ASSERT_EQ(g_ncoords, SHADER_LANES - 1);
    for (uint32_t k = 3; k < SHADER_LANES - 1; k++) {
        ASSERT_EQ(g_coords[k].has_grad, 1);
        ASSERT_TRUE(g_coords[k].dudx == 0.25f && g_coords[k].dudy == 0.0f);
        ASSERT_TRUE(g_coords[k].dvdx == 0.0f && g_coords[k].dvdy == 0.5f);
    }
    shader_prog_release(prog);
}

/* Results recorded from a Switch's GPU (Tegra X1): each instruction ran in a
 * fragment shader with x, y, z and w in R4-R7, read from a uniform buffer, and
 * its result was read back from an RGBA32_Uint render target. They settle what
 * the encodings alone do not: IMAD.HI adds C to the product's high word, and
 * I2I without .SAT zero-extends a narrow destination even when it is signed. */
static const struct {
    uint64_t insn; /* destination R0, replaced by r20 here */
    uint32_t in[4];
    uint32_t result;
} hw_results[] = {
    {0x5a00030000570400ull, {0xffffffff, 0xffffffff, 0x2, 0x0}, 0x3}, /* imad.u32 = x * y + z */
    {0x5a00030000570400ull, {0x80000000, 0x1, 0x80000000, 0x0}, 0x0}, /* imad.u32 = x * y + z */
    {0x5a00030000570400ull, {0xfffffff6, 0x3, 0x0, 0x0}, 0xffffffe2}, /* imad.u32 = x * y + z */
    {0x5a00030000570400ull, {0x80000000, 0x80000000, 0x1, 0x0}, 0x1}, /* imad.u32 = x * y + z */
    {0x5a40030000570400ull, {0xffffffff, 0xffffffff, 0x2, 0x0}, 0x0}, /* imad.hi.u32 = hi(x * y) + z */
    {0x5a40030000570400ull, {0x80000000, 0x1, 0x80000000, 0x0}, 0x80000000}, /* imad.hi.u32 = hi(x * y) + z */
    {0x5a40030000570400ull, {0xfffffff6, 0x3, 0x0, 0x0}, 0x2}, /* imad.hi.u32 = hi(x * y) + z */
    {0x5a40030000570400ull, {0x80000000, 0x80000000, 0x1, 0x0}, 0x40000001}, /* imad.hi.u32 = hi(x * y) + z */
    {0x5a61030000570400ull, {0xffffffff, 0xffffffff, 0x2, 0x0}, 0x2}, /* imad.hi.s32.s32 = hi(x * y) + z */
    {0x5a61030000570400ull, {0x80000000, 0x1, 0x80000000, 0x0}, 0x7fffffff}, /* imad.hi.s32.s32 = hi(x * y) + z */
    {0x5a61030000570400ull, {0xfffffff6, 0x3, 0x0, 0x0}, 0xffffffff}, /* imad.hi.s32.s32 = hi(x * y) + z */
    {0x5a61030000570400ull, {0x80000000, 0x80000000, 0x1, 0x0}, 0x40000001}, /* imad.hi.s32.s32 = hi(x * y) + z */
    {0x5a41030000570400ull, {0xffffffff, 0xffffffff, 0x2, 0x0}, 0x1}, /* imad.hi.s32.u32 = hi(x * y) + z */
    {0x5a41030000570400ull, {0x80000000, 0x1, 0x80000000, 0x0}, 0x7fffffff}, /* imad.hi.s32.u32 = hi(x * y) + z */
    {0x5a41030000570400ull, {0xfffffff6, 0x3, 0x0, 0x0}, 0xffffffff}, /* imad.hi.s32.u32 = hi(x * y) + z */
    {0x5a41030000570400ull, {0x80000000, 0x80000000, 0x1, 0x0}, 0xc0000001}, /* imad.hi.s32.u32 = hi(x * y) + z */
    {0x5a407f8000570400ull, {0xffffffff, 0xffffffff, 0x2, 0x0}, 0xfffffffe}, /* imad.hi.u32 = hi(x * y) */
    {0x5a407f8000570400ull, {0x80000000, 0x1, 0x80000000, 0x0}, 0x0}, /* imad.hi.u32 = hi(x * y) */
    {0x5a407f8000570400ull, {0xfffffff6, 0x3, 0x0, 0x0}, 0x2}, /* imad.hi.u32 = hi(x * y) */
    {0x5a407f8000570400ull, {0x80000000, 0x80000000, 0x1, 0x0}, 0x40000000}, /* imad.hi.u32 = hi(x * y) */
    {0x5a60030000570400ull, {0xffffffff, 0xffffffff, 0x2, 0x0}, 0x1}, /* imad.hi.u32.s32 = hi(x * y) + z */
    {0x5a60030000570400ull, {0x80000000, 0x1, 0x80000000, 0x0}, 0x80000000}, /* imad.hi.u32.s32 = hi(x * y) + z */
    {0x5a60030000570400ull, {0xfffffff6, 0x3, 0x0, 0x0}, 0x2}, /* imad.hi.u32.s32 = hi(x * y) + z */
    {0x5a60030000570400ull, {0x80000000, 0x80000000, 0x1, 0x0}, 0xc0000001}, /* imad.hi.u32.s32 = hi(x * y) + z */
    {0x5a21030000570400ull, {0xffffffff, 0xffffffff, 0x2, 0x0}, 0x3}, /* imad.s32.s32 = x * y + z */
    {0x5a21030000570400ull, {0x80000000, 0x1, 0x80000000, 0x0}, 0x0}, /* imad.s32.s32 = x * y + z */
    {0x5a21030000570400ull, {0xfffffff6, 0x3, 0x0, 0x0}, 0xffffffe2}, /* imad.s32.s32 = x * y + z */
    {0x5a21030000570400ull, {0x80000000, 0x80000000, 0x1, 0x0}, 0x1}, /* imad.s32.s32 = x * y + z */
    {0x5a40038000570400ull, {0xffffffff, 0xffffffff, 0x2, 0x0}, 0xfffffffe}, /* imad.hi.u32 = hi(x * y) + w */
    {0x5a40038000570400ull, {0x80000000, 0x1, 0x80000000, 0x0}, 0x0}, /* imad.hi.u32 = hi(x * y) + w */
    {0x5a40038000570400ull, {0xfffffff6, 0x3, 0x0, 0x0}, 0x2}, /* imad.hi.u32 = hi(x * y) + w */
    {0x5a40038000570400ull, {0x80000000, 0x80000000, 0x1, 0x0}, 0x40000000}, /* imad.hi.u32 = hi(x * y) + w */
    {0x5ce2000000473a00ull, {0x80000000, 0x0, 0x0, 0x0}, 0x80000000}, /* i2i.s32.s32 |x| */
    {0x5ce2000000473a00ull, {0xffffffff, 0x0, 0x0, 0x0}, 0x1}, /* i2i.s32.s32 |x| */
    {0x5ce2000000473a00ull, {0xfffffff6, 0x0, 0x0, 0x0}, 0xa}, /* i2i.s32.s32 |x| */
    {0x5ce0200000473a00ull, {0x80000000, 0x0, 0x0, 0x0}, 0x80000000}, /* i2i.s32.s32 -x */
    {0x5ce0200000473a00ull, {0xffffffff, 0x0, 0x0, 0x0}, 0x1}, /* i2i.s32.s32 -x */
    {0x5ce0200000473a00ull, {0xfffffff6, 0x0, 0x0, 0x0}, 0xa}, /* i2i.s32.s32 -x */
    {0x5ce2200000473a00ull, {0x80000000, 0x0, 0x0, 0x0}, 0x80000000}, /* i2i.s32.s32 -|x| */
    {0x5ce2200000473a00ull, {0xffffffff, 0x0, 0x0, 0x0}, 0xffffffff}, /* i2i.s32.s32 -|x| */
    {0x5ce2200000473a00ull, {0xfffffff6, 0x0, 0x0, 0x0}, 0xfffffff6}, /* i2i.s32.s32 -|x| */
    {0x5ce0200000470a00ull, {0x80000000, 0x0, 0x0, 0x0}, 0x80000000}, /* i2i.u32.u32 -x */
    {0x5ce0200000470a00ull, {0xffffffff, 0x0, 0x0, 0x0}, 0x1}, /* i2i.u32.u32 -x */
    {0x5ce0200000470a00ull, {0xfffffff6, 0x0, 0x0, 0x0}, 0xa}, /* i2i.u32.u32 -x */
    {0x5ce4000000472a00ull, {0x80000000, 0x0, 0x0, 0x0}, 0x0}, /* i2i.sat.u32.s32 x */
    {0x5ce4000000472a00ull, {0x12c, 0x0, 0x0, 0x0}, 0x12c}, /* i2i.sat.u32.s32 x */
    {0x5ce4000000472a00ull, {0xffffff00, 0x0, 0x0, 0x0}, 0x0}, /* i2i.sat.u32.s32 x */
    {0x5ce4000000472a00ull, {0x10000, 0x0, 0x0, 0x0}, 0x10000}, /* i2i.sat.u32.s32 x */
    {0x5ce4000000471a00ull, {0x80000000, 0x0, 0x0, 0x0}, 0x7fffffff}, /* i2i.sat.s32.u32 x */
    {0x5ce4000000471a00ull, {0x12c, 0x0, 0x0, 0x0}, 0x12c}, /* i2i.sat.s32.u32 x */
    {0x5ce4000000471a00ull, {0xffffff00, 0x0, 0x0, 0x0}, 0x7fffffff}, /* i2i.sat.s32.u32 x */
    {0x5ce4000000471a00ull, {0x10000, 0x0, 0x0, 0x0}, 0x10000}, /* i2i.sat.s32.u32 x */
    {0x5ce4000000473800ull, {0x80000000, 0x0, 0x0, 0x0}, 0xffffff80}, /* i2i.sat.s8.s32 x */
    {0x5ce4000000473800ull, {0x12c, 0x0, 0x0, 0x0}, 0x7f}, /* i2i.sat.s8.s32 x */
    {0x5ce4000000473800ull, {0xffffff00, 0x0, 0x0, 0x0}, 0xffffff80}, /* i2i.sat.s8.s32 x */
    {0x5ce4000000473800ull, {0x10000, 0x0, 0x0, 0x0}, 0x7f}, /* i2i.sat.s8.s32 x */
    {0x5ce4000000472900ull, {0x80000000, 0x0, 0x0, 0x0}, 0x0}, /* i2i.sat.u16.s32 x */
    {0x5ce4000000472900ull, {0x12c, 0x0, 0x0, 0x0}, 0x12c}, /* i2i.sat.u16.s32 x */
    {0x5ce4000000472900ull, {0xffffff00, 0x0, 0x0, 0x0}, 0x0}, /* i2i.sat.u16.s32 x */
    {0x5ce4000000472900ull, {0x10000, 0x0, 0x0, 0x0}, 0xffff}, /* i2i.sat.u16.s32 x */
    {0x5ce0000000473800ull, {0xffffffff, 0x0, 0x0, 0x0}, 0xff}, /* i2i.s8.s32 x */
    {0x5ce0000000473800ull, {0x12c, 0x0, 0x0, 0x0}, 0x2c}, /* i2i.s8.s32 x */
    {0x5ce0000000473800ull, {0x80, 0x0, 0x0, 0x0}, 0x80}, /* i2i.s8.s32 x */
    {0x5ce0000000473800ull, {0xfffffff6, 0x0, 0x0, 0x0}, 0xf6}, /* i2i.s8.s32 x */
    {0x5ce0000000472800ull, {0xffffffff, 0x0, 0x0, 0x0}, 0xff}, /* i2i.u8.s32 x */
    {0x5ce0000000472800ull, {0x12c, 0x0, 0x0, 0x0}, 0x2c}, /* i2i.u8.s32 x */
    {0x5ce0000000472800ull, {0x80, 0x0, 0x0, 0x0}, 0x80}, /* i2i.u8.s32 x */
    {0x5ce0000000472800ull, {0xfffffff6, 0x0, 0x0, 0x0}, 0xf6}, /* i2i.u8.s32 x */
    {0x5ce0000000471900ull, {0xffffffff, 0x0, 0x0, 0x0}, 0xffff}, /* i2i.s16.u32 x */
    {0x5ce0000000471900ull, {0x12c, 0x0, 0x0, 0x0}, 0x12c}, /* i2i.s16.u32 x */
    {0x5ce0000000471900ull, {0x80, 0x0, 0x0, 0x0}, 0x80}, /* i2i.s16.u32 x */
    {0x5ce0000000471900ull, {0xfffffff6, 0x0, 0x0, 0x0}, 0xfff6}, /* i2i.s16.u32 x */
    {0x5ce0000000472600ull, {0xffffffff, 0x0, 0x0, 0x0}, 0xffffffff}, /* i2i.u32.s16 x */
    {0x5ce0000000472600ull, {0x12c, 0x0, 0x0, 0x0}, 0x12c}, /* i2i.u32.s16 x */
    {0x5ce0000000472600ull, {0x80, 0x0, 0x0, 0x0}, 0x80}, /* i2i.u32.s16 x */
    {0x5ce0000000472600ull, {0xfffffff6, 0x0, 0x0, 0x0}, 0xfffffff6}, /* i2i.u32.s16 x */
    {0x5ce4200000472a00ull, {0x80000000, 0x0, 0x0, 0x0}, 0x80000000}, /* i2i.sat.u32.s32 -x */
    {0x5ce4200000472a00ull, {0xffffff80, 0x0, 0x0, 0x0}, 0x80}, /* i2i.sat.u32.s32 -x */
    {0x5ce4200000472a00ull, {0x5, 0x0, 0x0, 0x0}, 0x0}, /* i2i.sat.u32.s32 -x */
    {0x5ce6000000473a00ull, {0x80000000, 0x0, 0x0, 0x0}, 0x7fffffff}, /* i2i.sat.s32.s32 |x| */
    {0x5ce6000000473a00ull, {0xffffff80, 0x0, 0x0, 0x0}, 0x80}, /* i2i.sat.s32.s32 |x| */
    {0x5ce6000000473a00ull, {0x5, 0x0, 0x0, 0x0}, 0x5}, /* i2i.sat.s32.s32 |x| */
    {0x5ce2000000472a00ull, {0x80000000, 0x0, 0x0, 0x0}, 0x80000000}, /* i2i.u32.s32 |x| */
    {0x5ce2000000472a00ull, {0xffffff80, 0x0, 0x0, 0x0}, 0x80}, /* i2i.u32.s32 |x| */
    {0x5ce2000000472a00ull, {0x5, 0x0, 0x0, 0x0}, 0x5}, /* i2i.u32.s32 |x| */
    {0x5ce4200000473000ull, {0x80000000, 0x0, 0x0, 0x0}, 0x0}, /* i2i.sat.s8.s8 -x */
    {0x5ce4200000473000ull, {0xffffff80, 0x0, 0x0, 0x0}, 0x7f}, /* i2i.sat.s8.s8 -x */
    {0x5ce4200000473000ull, {0x5, 0x0, 0x0, 0x0}, 0xfffffffb}, /* i2i.sat.s8.s8 -x */
    {0x5b52038000570400ull, {0xffffffff, 0x1, 0x0, 0x0}, 0x0}, /* iset.lt.u32 x < y */
    {0x5b52038000570400ull, {0x5, 0x5, 0x0, 0x0}, 0x0}, /* iset.lt.u32 x < y */
    {0x5b52038000570400ull, {0x80000000, 0x7fffffff, 0x0, 0x0}, 0x0}, /* iset.lt.u32 x < y */
    {0x5b53138000570400ull, {0xffffffff, 0x1, 0x0, 0x0}, 0x3f800000}, /* iset.bf.lt.s32 x < y */
    {0x5b53138000570400ull, {0x5, 0x5, 0x0, 0x0}, 0x0}, /* iset.bf.lt.s32 x < y */
    {0x5b53138000570400ull, {0x80000000, 0x7fffffff, 0x0, 0x0}, 0x3f800000}, /* iset.bf.lt.s32 x < y */
    {0x5b5d038000570400ull, {0xffffffff, 0x1, 0x0, 0x0}, 0x0}, /* iset.ge.s32 x >= y */
    {0x5b5d038000570400ull, {0x5, 0x5, 0x0, 0x0}, 0xffffffff}, /* iset.ge.s32 x >= y */
    {0x5b5d038000570400ull, {0x80000000, 0x7fffffff, 0x0, 0x0}, 0x0}, /* iset.ge.s32 x >= y */
    {0x5b5a138000570400ull, {0xffffffff, 0x1, 0x0, 0x0}, 0x3f800000}, /* iset.bf.ne.u32 x != y */
    {0x5b5a138000570400ull, {0x5, 0x5, 0x0, 0x0}, 0x0}, /* iset.bf.ne.u32 x != y */
    {0x5b5a138000570400ull, {0x80000000, 0x7fffffff, 0x0, 0x0}, 0x3f800000}, /* iset.bf.ne.u32 x != y */
    {0x5ce0060000473200ull, {0x80ab12cd, 0x1, 0x0, 0x0}, 0xffffff80}, /* i2i.s32.s8 x.b3 */
    {0x5ce0060000473200ull, {0x7f80ff01, 0x1, 0x0, 0x0}, 0x7f}, /* i2i.s32.s8 x.b3 */
    {0x5ce0020000470200ull, {0x80ab12cd, 0x1, 0x0, 0x0}, 0x12}, /* i2i.u32.u8 x.b1 */
    {0x5ce0020000470200ull, {0x7f80ff01, 0x1, 0x0, 0x0}, 0xff}, /* i2i.u32.u8 x.b1 */
    {0x5ce0040000470600ull, {0x80ab12cd, 0x1, 0x0, 0x0}, 0x80ab}, /* i2i.u32.u16 x.h1 */
    {0x5ce0040000470600ull, {0x7f80ff01, 0x1, 0x0, 0x0}, 0x7f80}, /* i2i.u32.u16 x.h1 */
    {0x5ce0040000473600ull, {0x80ab12cd, 0x1, 0x0, 0x0}, 0xffff80ab}, /* i2i.s32.s16 x.h1 */
    {0x5ce0040000473600ull, {0x7f80ff01, 0x1, 0x0, 0x0}, 0x7f80}, /* i2i.s32.s16 x.h1 */
};

TEST(shader_integer_results_match_hardware) {
    for (uint32_t k = 0; k < sizeof(hw_results) / sizeof(hw_results[0]); k++) {
        const uint64_t insns[] = {hw_results[k].insn | D(20), OPC(0xe300) | PT_GUARD};
        uint64_t code[8];
        uint32_t n = assemble(insns, 2, code);
        shader_prog *prog = shader_prog_get(code, n);
        ASSERT_TRUE(prog != NULL);
        static shader_env e;
        static shader_group g;
        memset(&e, 0, sizeof(e));
        memset(&g, 0, sizeof(g));
        for (uint32_t r = 0; r < 4; r++) {
            e.r[4 + r] = hw_results[k].in[r];
            for (uint32_t l = 0; l < SHADER_LANES; l++) {
                g.r[4 + r][l] = hw_results[k].in[r];
            }
        }
        uint64_t bad = 0;
        ASSERT_EQ(shader_exec(prog, &e, &bad), 0);
        ASSERT_EQ(e.r[20], hw_results[k].result);
        ASSERT_EQ(shader_exec_group(prog, &g, 0xFF, &e, &bad), 0);
        for (uint32_t l = 0; l < SHADER_LANES; l++) {
            ASSERT_EQ(g.r[20][l], hw_results[k].result);
        }
        shader_prog_release(prog);
    }
}

/* On the same GPU, a 16-bit I2I source from byte 1 or 3, or a 32-bit one from
 * any byte but 0, stops the shader: these are reported, not given a value. */
TEST(shader_i2i_unaligned_selectors_are_reported) {
    const uint64_t forms[] = {
        OPC(0x5ce0) | PT_GUARD | D(1) | B(4) | (2ull << 8) | (1ull << 10) | (1ull << 41), /* u16 b1 */
        OPC(0x5ce0) | PT_GUARD | D(1) | B(4) | (2ull << 8) | (1ull << 10) | (3ull << 41), /* u16 b3 */
        OPC(0x5ce0) | PT_GUARD | D(1) | B(4) | (2ull << 8) | (2ull << 10) | (1ull << 41), /* u32 b1 */
        OPC(0x5ce0) | PT_GUARD | D(1) | B(4) | (2ull << 8) | (2ull << 10) | (2ull << 41), /* u32 b2 */
    };
    for (uint32_t k = 0; k < sizeof(forms) / sizeof(forms[0]); k++) {
        const uint64_t insns[] = {forms[k], OPC(0xe300) | PT_GUARD};
        uint64_t code[8];
        uint32_t n = assemble(insns, 2, code);
        shader_prog *prog = shader_prog_get(code, n);
        ASSERT_TRUE(prog != NULL);
        static shader_env e;
        static shader_group g;
        memset(&e, 0, sizeof(e));
        memset(&g, 0, sizeof(g));
        uint64_t bad = 0;
        ASSERT_EQ(shader_exec(prog, &e, &bad), -1);
        ASSERT_TRUE(bad == forms[k]);
        bad = 0;
        ASSERT_EQ(shader_exec_group(prog, &g, 0xFF, &e, &bad), -1);
        ASSERT_TRUE(bad == forms[k]);
        shader_prog_release(prog);
    }
}

TEST(shader_unknown_instruction_is_reported) {
    const uint64_t insns[] = {0xdeadbeefcaf00000ull | PT_GUARD, OPC(0xe300) | PT_GUARD};
    uint64_t code[8];
    uint32_t n = assemble(insns, 2, code);
    static shader_env e;
    memset(&e, 0, sizeof(e));
    uint64_t bad = 0;
    ASSERT_EQ(shader_run(code, n, &e, &bad), -1);
    ASSERT_TRUE(bad == (0xdeadbeefcaf00000ull | PT_GUARD));
}
