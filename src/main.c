/*
 * dcsplat - real-time 3D Gaussian splatting on the Sega Dreamcast.
 *
 * How it works
 * ------------
 * Each splat is a 3D Gaussian: a position, a 3x3 covariance and a colour.
 * Every frame the SH-4 projects each Gaussian to a 2D ellipse on screen
 * (EWA splatting: Sigma2D = J W Sigma W^T J^T), finds the ellipse axes with a
 * closed-form 2x2 eigen-decomposition, and emits one textured quad whose
 * texture is a Gaussian falloff. Colour/opacity is modulated per splat.
 *
 * The part that makes this a good fit for the Dreamcast: Gaussian splats must
 * be alpha-blended back to front. PC renderers spend a large share of their
 * frame sorting splats. The PowerVR2 does order-independent, per-pixel sorting
 * of translucent polygons in hardware ("autosort"), so the CPU never sorts.
 */
#include <kos.h>
#include <dc/fmath.h>
#include <dc/matrix.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <dc/sound/sound.h>
#include <dc/sound/stream.h>
#include <dc/spu.h>
#include <assert.h>
#include <stdarg.h>
#include <dc/sd.h>
#include <fat/fs_fat.h>
#include <malloc.h>
#include <unistd.h>

/* Diagnostic build (-DDCSPLAT_DIAG): progress checkpoints printed to the
   screen through KOS's framebuffer console, to find where start-up stalls on
   real hardware. They stay visible until the first frame is fully drawn. */
#ifdef DCSPLAT_DIAG
/* ...and kept in a log that the title screen draws each frame, with a live
   line of counters, so it stays readable once the PowerVR owns the screen. */
#define DIAG_LINES 14
static char diag_log[DIAG_LINES][44];
static int diag_n;
static const char *diag_stage = "";
static void diag_add(const char *msg) {
    if(diag_n == DIAG_LINES) {
        memmove(diag_log[0], diag_log[1], sizeof(diag_log[0]) * (DIAG_LINES - 1));
        diag_n--;
    }
    snprintf(diag_log[diag_n++], sizeof(diag_log[0]), "%.43s", msg);
}
#define DIAG(...) do { char _m[96]; snprintf(_m, sizeof(_m), __VA_ARGS__); \
                       printf("%s\n", _m); diag_add(_m); } while(0)
#define DIAG_STAGE(s) (diag_stage = (s))
#else
#define DIAG_STAGE(s) do { } while(0)
#define DIAG(...) do { } while(0)
#endif

/* How 32-byte blocks reach the Tile Accelerator: normally the direct-render
   store-queue path; with DCSPLAT_PRIM_EMIT (a hardware test) through
   pvr_prim(), the standard path the plasma example uses. */
#ifdef DCSPLAT_PRIM_EMIT
static uint32_t prim_block[8] __attribute__((aligned(32)));
#define DR_TARGET() ((void *)prim_block)
#define DR_COMMIT(p) ((void)(p), pvr_prim(prim_block, 32))
#else
#define DR_TARGET() pvr_dr_target()
#define DR_COMMIT(p) pvr_dr_commit(p)
#endif

/* Resolution: 640x480, or 320x240 (hold A) for a quarter of the pixels on
   the fill-rate-bound PowerVR. 3D projects at the real size (SCREEN_W/H,
   focal); 2D (HUD, title, logo) is laid out in 640x480 and scaled. */
static float res_scale = 1.0f;
static int lowres;
/* HUD font pixel, in the 640x480 layout: 2, which is two screen pixels at
   640x480 and exactly one at 320x240. A character cell is 6x8 font pixels. */
#define HUD_P 2.0f
#define HUD_ADVANCE (6.0f * HUD_P)
#define SCREEN_W (640.0f * res_scale)
#define SCREEN_H (480.0f * res_scale)
#define VIRT_W 640.0f
#define MAX_SPLATS 16000
#define BYTES_PER_SPLAT (32 + 64)         /* sprite header + sprite */
#define SIGMA_K 2.0f                      /* quad half-size, in standard deviations: 2.0
                                             drew the console's frames ~25% faster than 2.5 */
#define TEX_SIZE 64

#ifdef DCSPLAT_PVRTEST
/* Hardware self-test: the PVR is set up once per configuration in turn. */
typedef struct {
    const char *name; int op, tr, pt, vbuf, ovf, sort; float sigma;
    int tex, filter; float clamp; int lowres;
} pvrtest_cfg_t;
#define PVRTEST_VBUF (MAX_SPLATS * BYTES_PER_SPLAT + 320 * 1024)
#define PVRTEST_PVR PVR_BINSIZE_16, PVR_BINSIZE_32, PVR_BINSIZE_16, PVRTEST_VBUF, 12, 1
/* Round 1: the PVR setup is sound, autosort's render time is the problem.
   Round 2: presort is 4-5x faster; the PowerVR is fill-rate bound.
   Round 3: ways to cut fill, each against the baseline, camera held still. */
static const pvrtest_cfg_t pvrtest_cfgs[] = {
    { "BASE",     PVRTEST_PVR, 2.5f, 64, PVR_FILTER_BILINEAR, 1e9f,  0 },
    { "2.0 SIG",  PVRTEST_PVR, 2.0f, 64, PVR_FILTER_BILINEAR, 1e9f,  0 },
    { "TEX 16",   PVRTEST_PVR, 2.5f, 16, PVR_FILTER_BILINEAR, 1e9f,  0 },
    { "POINT",    PVRTEST_PVR, 2.5f, 64, PVR_FILTER_NONE,     1e9f,  0 },
    { "CLAMP 48", PVRTEST_PVR, 2.5f, 64, PVR_FILTER_BILINEAR, 48.0f, 0 },
    { "ALL 4",    PVRTEST_PVR, 2.0f, 16, PVR_FILTER_NONE,     48.0f, 0 },
    { "320X240",  PVRTEST_PVR, 2.5f, 64, PVR_FILTER_BILINEAR, 1e9f,  1 },
    { "320+ALL4", PVRTEST_PVR, 2.0f, 16, PVR_FILTER_NONE,     24.0f, 1 },
};
#define PVRTEST_CFGS (int)(sizeof(pvrtest_cfgs) / sizeof(pvrtest_cfgs[0]))
static int pvrtest_ci;
#define OP_BINS (pvrtest_cfgs[pvrtest_ci].op)
#define TR_BINS (pvrtest_cfgs[pvrtest_ci].tr)
#define PT_BINS (pvrtest_cfgs[pvrtest_ci].pt)
#define PT_LIST_ON (pvrtest_cfgs[pvrtest_ci].pt != PVR_BINSIZE_0)
#define VBUF_SIZE (pvrtest_cfgs[pvrtest_ci].vbuf)
#define OVF_COUNT (pvrtest_cfgs[pvrtest_ci].ovf)
#define DRAW_CAP MAX_SPLATS
#else
#define OP_BINS PVR_BINSIZE_16
#if defined(DCSPLAT_LOWVRAM) || defined(DCSPLAT_PVR_DEFAULTS)
#define OVF_COUNT 4
#else
#define OVF_COUNT 12                      /* hot tiles hold thousands of splats; the
                                             console used at most 5.2 of these (398 KB) */
#endif
#if defined(DCSPLAT_PVR_DEFAULTS) || defined(DCSPLAT_TR16)
#define TR_BINS PVR_BINSIZE_16
#else
#define TR_BINS PVR_BINSIZE_32
#endif
#if defined(DCSPLAT_PVR_DEFAULTS) || defined(DCSPLAT_NO_PT)
#define PT_BINS PVR_BINSIZE_0
#define PT_LIST_ON 0
#else
#define PT_BINS PVR_BINSIZE_16
#define PT_LIST_ON 1
#endif
#if defined(DCSPLAT_PVR_DEFAULTS)
#define VBUF_SIZE (512 * 1024)
#define DRAW_CAP 5000                     /* 96 bytes each must fit 512 KB */
#elif defined(DCSPLAT_VBUF_ROUND)
#define VBUF_SIZE (2 * 1024 * 1024)
#define DRAW_CAP MAX_SPLATS
#else
/* Room for every splat plus the rest of the frame: the plinth, case, HUD
   and logo took 212-244 KB on the console. Running out (PRM errors) froze
   the display. */
#define VBUF_SIZE (MAX_SPLATS * BYTES_PER_SPLAT + 320 * 1024)
#define DRAW_CAP MAX_SPLATS
#endif
#endif /* DCSPLAT_PVRTEST */
/* Background colours chosen to be exact in the 16-bit (RGB565) framebuffer:
   otherwise plain background and pixels blended through a transparent sprite
   round to different levels, and a sprite's outline shows. */
#define RGB565_BG(r5, g6, b5) (r5) / 31.0f, (g6) / 63.0f, (b5) / 31.0f
#define TITLE_BG RGB565_BG(4, 9, 5)                 /* dark slate: text reads clearly */
#define SCENE_BG RGB565_BG(0, 1, 1)                 /* near black */

/* 64 bytes = two SH-4 cache lines. m[] holds the columns of M, where the
   splat's covariance is Sigma = M M^T; the 4th float of each is 0 so a
   column can go straight through ftrv as a direction. */
typedef struct {
    float px, py, pz;
    uint32_t argb;
    float m[3][4];
} __attribute__((aligned(32))) splat_t;

static splat_t *splats;
static int splat_total;

/* Sprite headers: plain, with table fog, and with the offset ("specular")
   colour enabled for the additive glow mode. */
static pvr_sprite_hdr_t hdr_plain, hdr_fog, hdr_spec;
static pvr_poly_hdr_t hud_hdr, case_op_hdr, case_tr_hdr, plinth_bump_hdr, plinth_col_hdr;
static pvr_ptr_t marble_tex, marble_bump;
static pvr_poly_hdr_t plaque_bump_hdr, plaque_col_hdr;
static pvr_ptr_t plaque_tex, plaque_bump;
/* logo: a soft-edged solid disc for the three ellipses, and the wordmark */
static pvr_sprite_hdr_t hdr_disc, hdr_word;
static pvr_ptr_t disc_tex, word_tex;
#define WORD_W 512
#define WORD_H 128
static int pvr_ready;
static pvr_ptr_t gauss_tex;

/* Camera (orbit around a target). */
static float cam_az = 0.6f, cam_el = 0.3f, cam_dist = 10.0f;
static float cam_ty = 1.3f;
#define focal (554.0f * res_scale)       /* 60 degree vertical-ish FOV */

/* Lighting experiments, cycled with Y. */
enum { LIGHT_OFF, LIGHT_FOG, LIGHT_GLOW, LIGHT_DIFFUSE, LIGHT_DIFFUSE_FOG, LIGHT_MODES };
static const char *const light_names[LIGHT_MODES] = {
    "BAKED", "FOG HEADLAMP", "POINT GLOW", "DIFFUSE", "DIFFUSE + FOG"
};
/* Diffuse by default. On the console it costs nothing you can see: the
   PowerVR's fill rate sets the frame rate, and relighting is CPU work
   (about 3 ms) done while the PowerVR draws the previous frame. */
static int light_mode = LIGHT_DIFFUSE;
static int music_variant;                 /* 0 = encoding A, 1 = B (see music_load) */
static uint32_t *lit_cols;                /* cached diffuse colours, see update_lighting() */
static int lit_phase, lit_valid;
/* Splat quad extent: 2.5 sigma (default) or 2.0 (about 35% less fill), as an
   A/B test for the PowerVR. The texture is built for 2.5 sigma, so the
   smaller quad samples its middle 80%. Hold X to switch. */
static float sigma_k = SIGMA_K;
static uint32_t spr_auv = 0x00000000, spr_buv = 0x3f800000, spr_cuv = 0x3f803f80;
static void gauss_upload(void);
/* The splat texture always spans the whole quad and falls to zero at its
   edge, so it is remade for each extent (no faint square outline). */
static void set_extent(float k) {
    sigma_k = k;
    spr_auv = PVR_PACK_16BIT_UV(0.0f, 0.0f);
    spr_buv = PVR_PACK_16BIT_UV(1.0f, 0.0f);
    spr_cuv = PVR_PACK_16BIT_UV(1.0f, 1.0f);
    gauss_upload();
}

/* Translucency ordering: 0 = PowerVR autosort (per pixel, in hardware),
   1 = CPU presort (per splat, bucket sort by depth; the PowerVR then blends in
   submission order). Hold Start to switch: a hardware A/B test. */
/* Presort by default: on the real PowerVR, autosort's cost grows with the
   square of the overlap in each tile, and thousands of overlapping splats
   took it from 13 ms to over 200 ms a frame (Flycast doesn't model this). */
static int sort_mode = 1;
typedef struct {
    float sx, sy, iz, ax, ay, bx, by;
    uint32_t col, spec;
} sorted_splat_t;                         /* 36 bytes */
#define SORT_BUCKETS 4096
static sorted_splat_t *sort_recs;
static uint16_t *sort_keys, *sort_order;
static float watermark_time;
static float light_pos[3];
static float light_range2;                /* attenuation: range^2 / (range^2 + d^2) */
#define LIGHT_AMBIENT 44                  /* /256: how dark the scene goes when lit */
#define LIGHT_GAIN 2.6f

/* Settings controlled from the pad. */
static int draw_count;
/* Auto detail. The real PowerVR is fill-rate bound: each splat cost about
   13 us of render time on the console (Flycast reports none of it). Splats
   are stored most important first, so the controller draws the first
   detail_cap of them, sized from the measured render time to hold a target
   frame rate. D-pad up/down steps the target; the last step draws all. */
static const int detail_fps[] = { 10, 15, 20, 30, 0 };
#define DETAIL_LEVELS 5
#define DETAIL_DEFAULT 1                  /* 15 fps */
#define DETAIL_ALL 4
static int detail_level = DETAIL_DEFAULT;
static int detail_cap = MAX_SPLATS;
static int director_on = 1;               /* automatic camera; manual input turns it off */
static int show_hud = 1;
static volatile uint32_t pad_glitches;   /* phantom presses the debounce caught */
static uint32_t hud_toggles;              /* shown in the HUD: tells a flaky B button from lost frames */
static int size_mode;                     /* 0 = 1x, 1 = 0.5x, 2 = 0.25x */
static const float size_mul[3] = { 1.0f, 0.5f, 0.25f };

/* Stats. */
static int last_drawn;
static float cpu_ms;

/* ------------------------------------------------------------------------ */
/* Scene loading                                                             */
/* ------------------------------------------------------------------------ */

/* Scene files are found at startup: on a disc build in /cd/scenes, otherwise
   in the romdisk. Only one scene is in RAM at a time (1 MB at 16k splats). */
typedef struct {
    char magic[4];                        /* "DCGS" */
    uint32_t version;                     /* 4 */
    uint32_t count;
    float camera[4];                      /* az, el, dist, target height */
    float box_min[3], box_max[3];         /* bounds of the subject */
    uint32_t flags;                       /* bit 0: glass display case */
    char title[40];
} gsp_header_t;                           /* 96 bytes */

/* Assets: on a disc build they sit on the CD (the program carries no
   romdisk); otherwise in the romdisk. */
static const char *asset_path(const char *name) {
    static char buf[4][96];
    static int k;
    char *p = buf[k++ & 3];
    snprintf(p, 96, "/cd/%s", name);
    file_t f = fs_open(p, O_RDONLY);
    if(f >= 0) {
        fs_close(f);
        return p;
    }
    snprintf(p, 96, "/rd/%s", name);
    return p;
}

/* A whole file: mapped in place on the romdisk, read into RAM from the CD.
   Returns NULL if missing. */
/* Every frame goes through here: the watchdog (see crash_install) counts
   them to tell a hang from a slow moment. */
static volatile uint32_t heartbeat;
static uint32_t wait_timeouts;            /* the PVR didn't take a new frame within 100 ms */

/* The last few things the player did, with the frame number, for the crash
   screens: "it froze after a scene change" becomes which change, when. */
#define EVENTS 8
static char events[EVENTS][28];
static int event_n;
static void note_event(const char *fmt, ...) {
    va_list ap;
    char *d = events[event_n++ % EVENTS];
    int k = snprintf(d, sizeof(events[0]), "%lu ", (unsigned long)heartbeat);
    va_start(ap, fmt);
    vsnprintf(d + k, sizeof(events[0]) - k, fmt, ap);
    va_end(ap);
}

static void pvr_stalled(void);
static inline void frame_wait(void) {
    heartbeat++;
    /* Keep waiting while the PVR is still busy (each wait gives up after
       100 ms): starting a new scene on top of an unfinished one corrupts
       both. After 5 s, go on regardless. */
    int n = 0;
    while(pvr_wait_ready() < 0) {
        wait_timeouts++;
        if(++n == 50)
            pvr_stalled();                  /* 5 s: it isn't coming back */
    }
}

/* The PVR's error interrupts, counted (then passed on to KOS as before):
   ISP out of memory, strip halt, parameter out of memory, OPB out of
   memory, TA input error, TA input overflow. */
void pvr_int_handler(uint32_t code, void *data);   /* KOS's own */
static volatile uint32_t pvr_errs[6];
static void pvr_err_hook(uint32_t code, void *data) {
    if(code >= ASIC_EVT_PVR_ISP_OUTOFMEM && code <= ASIC_EVT_PVR_TA_INPUT_OVERFLOW)
        pvr_errs[code - ASIC_EVT_PVR_ISP_OUTOFMEM]++;
    pvr_int_handler(code, data);
}
static void pvr_count_errors(void) {
    for(uint16_t c = ASIC_EVT_PVR_ISP_OUTOFMEM; c <= ASIC_EVT_PVR_TA_INPUT_OVERFLOW; c++)
        asic_evt_set_handler(c, pvr_err_hook, NULL);
}

static const uint8_t *load_asset(const char *name, size_t *size) {
    file_t f = fs_open(asset_path(name), O_RDONLY);
    if(f < 0)
        return NULL;
    *size = fs_total(f);
    const uint8_t *p = fs_mmap(f);
    if(!p) {
        uint8_t *buf = memalign(32, *size);
        if(buf && fs_read(f, buf, *size) == (ssize_t)*size)
            p = buf;
        else
            free(buf);
    }
    if(!p)
        fs_close(f);                          /* a mapped file stays open */
    return p;
}

/* Shown on screen: there is no console on a TV. */
static char warn_text[64];
static void warn(const char *msg) {
    printf("%s\n", msg);
    snprintf(warn_text, sizeof(warn_text), "%s", msg);
}

#define MAX_SCENES 32
static char scene_paths[MAX_SCENES][64];
static int scene_count, scene_index;
static char scene_title[40];
static float cam_default[4];

/* Glass display case (object scenes): case box, plinth below it. */
static float case_lo[3], case_hi[3], plinth_lo[3], plinth_hi[3];
static float case_radius;                 /* target to farthest case corner */
static int has_case, show_case = 1;
/* Brass plaque on the plinth face that points at the starting camera:
   corners in uv order (0,0) (1,0) (1,1) (0,1), its normal and "right". */
static float plaque_pts[2][4][3], plaque_n[2][3], plaque_right[2][3];
static float plaque_back[2][4][3];        /* the same corners, on the stone's surface */
static float plinth_chamfer;              /* 45-degree bevel on the plinth's edges */

/* Scan-line transition: everything above clip_y is hidden. The old scene
   dissolves top-down, the new one loads while the screen is empty and then
   builds up bottom-up; splats within scan_band below the plane glow. */
enum { TRANS_NONE, TRANS_OUT, TRANS_IN };
static int trans_state, trans_step;
static float trans_t, trans_out_s, trans_in_s;
static float clip_y = 1e30f, scan_band = 1.0f;
static float scene_lo[3], scene_hi[3];    /* subject bounds from the header */
static void make_plaque(const char *title);

/* Scenes on an SD card in the serial-port adapter, in /dcsplat on its first
   (FAT) partition. They're read one at a time when the scene changes, so
   the program stays small enough for DreamShell to launch. The adapter
   shares the serial port with the debug console, so the console goes quiet
   while the card is mounted. Flycast has no SD adapter: the mount fails and
   the scenes come from the romdisk instead. */
static kos_blockdev_t sd_dev;
static int sd_mounted;
static const char *scene_source = "RD";
static const char *sd_status = "NO SD CARD";

static void mount_sd(void) {
    uint8_t ptype;
    dbgio_dev_select("null");
    if(sd_init() == 0) {
        if(sd_blockdev_for_partition(0, &sd_dev, &ptype) != 0)
            sd_status = "SD CARD HAS NO PARTITION";
        else if(fs_fat_init() != 0 || fs_fat_mount("/sd", &sd_dev, FS_FAT_MOUNT_READONLY) != 0)
            sd_status = "SD CARD IS NOT FAT";
        else {
            sd_mounted = 1;
            sd_status = "NO DCSPLAT FOLDER ON THE SD CARD";
            return;                        /* the console stays off */
        }
        sd_shutdown();
    }
    dbgio_dev_select("scif");
    printf("no SD card: scenes from the romdisk\n");
}

static void load_progress(float p);
static uint64_t load_start_ms;
static char load_title[40];

static int by_name(const void *a, const void *b) {
    return strcmp((const char *)a, (const char *)b);
}

static void find_scenes(void) {
    static const char *const dirs[] = { "/sd/dcsplat", "/cd/scenes", "/rd" };
    static const char *const names[] = { "SD", "CD", "RD" };
    for(size_t d = 0; d < sizeof(dirs) / sizeof(dirs[0]) && !scene_count; d++) {
        if(d == 0 && !sd_mounted)
            continue;
        scene_source = names[d];
        DIR *dir = opendir(dirs[d]);
        if(!dir)
            continue;
        struct dirent *e;
        while((e = readdir(dir)) && scene_count < MAX_SCENES) {
            size_t len = strlen(e->d_name);
            if(len > 4 && !strcmp(e->d_name + len - 4, ".gsp"))
                snprintf(scene_paths[scene_count++], 64, "%s/%s", dirs[d], e->d_name);
        }
        closedir(dir);
    }
    qsort(scene_paths, scene_count, sizeof(scene_paths[0]), by_name);
    printf("found %d scenes\n", scene_count);
}

static int load_scene(int idx) {
    const char *path = scene_paths[idx];
    FILE *f = fopen(path, "rb");
    if(!f) {
        printf("cannot open %s\n", path);
        return -1;
    }

    gsp_header_t hdr;
    if(fread(&hdr, sizeof(hdr), 1, f) != 1 || memcmp(hdr.magic, "DCGS", 4) || hdr.version != 4) {
        printf("bad scene file %s\n", path);
        fclose(f);
        return -1;
    }

    int n = (int)hdr.count;
    if(n > MAX_SPLATS)
        n = MAX_SPLATS;
    memcpy(load_title, hdr.title, sizeof(load_title));
    load_title[sizeof(load_title) - 1] = 0;
    load_start_ms = timer_ms_gettime64();
    /* In pieces, keeping the music fed and the watchdog quiet, and showing
       a loading screen if it's slow: the SD card reads at only a few hundred
       KB/s. */
    for(int done = 0; done < n; ) {
        int k = n - done < 256 ? n - done : 256;
        if((int)fread(splats + done, sizeof(splat_t), k, f) != k) {
            printf("short read in %s\n", path);
            fclose(f);
            return -1;
        }
        done += k;
        load_progress((float)done / (float)n);
    }
    fclose(f);

    scene_index = idx;
    splat_total = n;
    if(n > DRAW_CAP) n = DRAW_CAP;
    splat_total = n;
    draw_count = n;
    memcpy(cam_default, hdr.camera, sizeof(cam_default));
    memcpy(scene_title, hdr.title, sizeof(scene_title));
    lit_valid = 0;                        /* relight everything for the new scene */

    has_case = hdr.flags & 1;
    memcpy(scene_lo, hdr.box_min, sizeof(scene_lo));
    memcpy(scene_hi, hdr.box_max, sizeof(scene_hi));
    float ext = 0.0f;
    for(int a = 0; a < 3; a++)
        if(hdr.box_max[a] - hdr.box_min[a] > ext) ext = hdr.box_max[a] - hdr.box_min[a];
    case_radius = 0.0f;
    for(int a = 0; a < 3; a++) {
        float m = (a == 1) ? 0.0f : 0.03f * ext;          /* the case sits on the plinth */
        case_lo[a] = hdr.box_min[a] - m;
        case_hi[a] = hdr.box_max[a] + (a == 1 ? 0.03f * ext : m);
        plinth_lo[a] = case_lo[a] - 0.05f * ext;
        plinth_hi[a] = case_hi[a] + 0.05f * ext;
        float c = (a == 1) ? hdr.camera[3] : 0.0f;          /* orbit target */
        float far = fmaxf(fabsf(case_lo[a] - c), fabsf(case_hi[a] - c));
        case_radius += far * far;
    }
    case_radius = sqrtf(case_radius);
    plinth_hi[1] = case_lo[1];
    plinth_lo[1] = case_lo[1] - 0.22f * ext;

    plinth_chamfer = 0.12f * (plinth_hi[1] - plinth_lo[1]);

    /* Plaques: on the side face most facing the starting camera and on the
       one opposite, 8:1 like their texture, centred on the flat (unbevelled)
       part of the face and standing just proud of the stone. */
    for(int side = 0; side < 2; side++) {
        static const float sides[4][3] = { {-1, 0, 0}, {1, 0, 0}, {0, 0, -1}, {0, 0, 1} };
        float dx = sinf(hdr.camera[0]), dz = cosf(hdr.camera[0]);
        int best = 0;
        for(int i = 1; i < 4; i++)
            if(sides[i][0] * dx + sides[i][2] * dz > sides[best][0] * dx + sides[best][2] * dz)
                best = i;
        float n[3] = { sides[best][0], 0.0f, sides[best][2] };
        if(side) { n[0] = -n[0]; n[2] = -n[2]; }
        float face_w = ((n[0] != 0.0f) ? plinth_hi[2] - plinth_lo[2] : plinth_hi[0] - plinth_lo[0])
                     - 2.0f * plinth_chamfer;
        float face_h = plinth_hi[1] - plinth_lo[1] - plinth_chamfer;
        float pw = 0.62f * face_w, ph = pw / 8.0f;
        if(ph > 0.55f * face_h) { ph = 0.55f * face_h; pw = ph * 8.0f; }
        float cxp = 0.5f * (plinth_lo[0] + plinth_hi[0]), czp = 0.5f * (plinth_lo[2] + plinth_hi[2]);
        float hx = 0.5f * (plinth_hi[0] - plinth_lo[0]), hz = 0.5f * (plinth_hi[2] - plinth_lo[2]);
        /* the plate stands proud of the stone by `thick` */
        const float thick = 0.015f * ext;
        float centre[3] = { cxp + n[0] * (hx + thick),
                            plinth_lo[1] + 0.5f * face_h,
                            czp + n[2] * (hz + thick) };
        float *pn = plaque_n[side], *pr = plaque_right[side];
        pn[0] = n[0]; pn[1] = 0.0f; pn[2] = n[2];
        pr[0] = n[2]; pr[1] = 0.0f; pr[2] = -n[0];       /* (-n) x up: reads left to right */
        static const float su[4] = { -1, 1, 1, -1 }, sv[4] = { 1, 1, -1, -1 };
        for(int k = 0; k < 4; k++)
            for(int a = 0; a < 3; a++)
                plaque_pts[side][k][a] = centre[a] + pr[a] * su[k] * 0.5f * pw
                                       + (a == 1 ? sv[k] * 0.5f * ph : 0.0f);
        for(int k = 0; k < 4; k++)
            for(int a = 0; a < 3; a++)
                plaque_back[side][k][a] = plaque_pts[side][k][a] - n[a] * thick;
    }
    if(has_case)
        make_plaque(scene_title);
    scene_title[sizeof(scene_title) - 1] = 0;
    cam_az = cam_default[0]; cam_el = cam_default[1];
    cam_dist = cam_default[2]; cam_ty = cam_default[3];
    printf("scene %d/%d: %s (%d splats)\n", idx + 1, scene_count, scene_title, n);
    return 0;
}

static void director_reset(void);
static void apply_fog(void);
static const char *director_shot_name(void);
static void draw_glass(int which);
static void draw_scan_plane(void);
static void draw_watermark(float t);

/* Switch scene by `step`, skipping any file that fails to load. */
static void change_scene(int step) {
    for(int tries = 0; tries < scene_count; tries++) {
        int idx = ((scene_index + step * (tries + 1)) % scene_count + scene_count) % scene_count;
        if(load_scene(idx) == 0) {
            note_event("LOADED %d", idx + 1);
            director_reset();
            apply_fog();
            return;
        }
    }
}

/* Start a scan-line transition to the scene `step` away. `fast` for D-pad
   switching, slow for attract mode. */
static void request_scene(int step, int fast) {
    if(trans_state == TRANS_OUT)
        return;                                       /* already on the way out */
    note_event("SCENE %+d", step);
    trans_out_s = fast ? 0.35f : 0.8f;
    trans_in_s = fast ? 0.6f : 1.2f;
    trans_step = step;
    /* reversing mid build-up: dissolve from the current height */
    trans_t = (trans_state == TRANS_IN) ? 1.0f - trans_t : 0.0f;
    trans_state = TRANS_OUT;
}

static float smooth(float u);

static void transition_update(float dt) {
    if(trans_state == TRANS_NONE) {
        clip_y = 1e30f;
        return;
    }
    if(trans_state == TRANS_OUT) {
        trans_t += dt / trans_out_s;
        if(trans_t >= 1.0f) {                         /* screen is empty: swap scenes */
            change_scene(trans_step);
            trans_state = TRANS_IN;
            trans_t = 0.0f;
        }
    }
    else {
        trans_t += dt / trans_in_s;
        if(trans_t >= 1.0f) {
            trans_state = TRANS_NONE;
            clip_y = 1e30f;
            return;
        }
    }
    int cased = has_case && show_case;
    float lo = cased ? plinth_lo[1] : scene_lo[1];
    float hi = cased ? case_hi[1] : scene_hi[1];
    float m = 0.03f * (hi - lo);
    lo -= m; hi += m;
    float e = smooth(trans_t);
    clip_y = (trans_state == TRANS_OUT) ? hi + (lo - hi) * e : lo + (hi - lo) * e;
    scan_band = 0.07f * (hi - lo);
}

/* ------------------------------------------------------------------------ */
/* PVR setup                                                                 */
/* ------------------------------------------------------------------------ */

/* The splat texture's size and filter, and a cap on a splat's on-screen
   radius: fill-rate experiments in the self-test (defaults unchanged). */
/* 16x16: the 64x64 texture overflowed the PowerVR's texture cache, and the
   console drew the same frames 2.5x faster with 16x16 (TEX_SIZE is the
   largest the self-test may ask for). */
static int gauss_size = 16;
static int gauss_filter = PVR_FILTER_BILINEAR;
static float splat_clamp_r = 1e9f;

static void gauss_upload(void) {
    static uint16_t pix[TEX_SIZE * TEX_SIZE];
    const int TS = gauss_size;
    if(!gauss_tex)
        return;
    /* Falloff to sigma_k sigma at the quad edge, rescaled so the edge reaches
       0 exactly and the quad's outline never shows. */
    const float g = -0.5f * sigma_k * sigma_k;
    const float edge = expf(g);

    for(int y = 0; y < TS; y++) {
        for(int x = 0; x < TS; x++) {
            float u = ((x + 0.5f) / TS) * 2.0f - 1.0f;
            float v = ((y + 0.5f) / TS) * 2.0f - 1.0f;
            float a = (expf(g * (u * u + v * v)) - edge) / (1.0f - edge);
            if(a < 0.0f) a = 0.0f;
            int a4 = (int)(a * 15.0f + 0.5f);
            pix[y * TS + x] = (uint16_t)((a4 << 12) | 0x0fff);
        }
    }

    pvr_txr_load_ex(pix, gauss_tex, TS, TS, PVR_TXRLOAD_16BPP);
}

static void make_gauss_texture(void) {
    gauss_tex = pvr_mem_malloc(gauss_size * gauss_size * 2);
    gauss_upload();
}

/* ------------------------------------------------------------------------ */
/* Procedural marble: a seamless colour texture and its PowerVR bump map    */
/* ------------------------------------------------------------------------ */

#define MARBLE 256

static uint32_t hash3(int x, int y, int o) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + (uint32_t)o * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

/* Value noise on a lattice of `cells` per texture width, wrapped so the
   texture tiles without seams. */
static float vnoise(float u, float v, int cells, int o) {
    float x = u * cells, y = v * cells;
    int ix = (int)x, iy = (int)y;
    float fx = x - ix, fy = y - iy;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    int x0 = ix % cells, x1 = (ix + 1) % cells, y0 = iy % cells, y1 = (iy + 1) % cells;
    float a = (hash3(x0, y0, o) & 0xffff) / 65535.0f, b = (hash3(x1, y0, o) & 0xffff) / 65535.0f;
    float c = (hash3(x0, y1, o) & 0xffff) / 65535.0f, d = (hash3(x1, y1, o) & 0xffff) / 65535.0f;
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
}

static float fbm(float u, float v, int cells, int octaves, int seed) {
    float sum = 0.0f, amp = 0.5f, norm = 0.0f;
    for(int o = 0; o < octaves; o++, cells *= 2, amp *= 0.5f) {
        sum += amp * vnoise(u, v, cells, seed + o);
        norm += amp;
    }
    return sum / norm;
}

static void make_marble_textures(void) {
    uint16_t *col = malloc(MARBLE * MARBLE * 2);
    uint16_t *bump = malloc(MARBLE * MARBLE * 2);
    float *h = malloc(MARBLE * MARBLE * sizeof(float));

    for(int y = 0; y < MARBLE; y++) {
        for(int x = 0; x < MARBLE; x++) {
            float u = (float)x / MARBLE, v = (float)y / MARBLE;
            /* diagonal veins, warped by turbulence; integer frequencies keep it seamless */
            float turb = fbm(u, v, 4, 5, 1);
            float t = sinf(2.0f * F_PI * (u + 2.0f * v + 1.6f * turb));
            float vein = 1.0f - fabsf(t);
            vein = vein * vein * vein * vein * vein * vein;
            vein *= vein;                                  /* thin veins */
            float cloud = fbm(u, v, 8, 4, 7);
            float r = 0.86f + 0.10f * cloud, g = 0.84f + 0.10f * cloud, b = 0.80f + 0.10f * cloud;
            float k = 0.50f * vein;
            r += (0.30f - r) * k; g += (0.35f - g) * k; b += (0.34f - b) * k;
            col[y * MARBLE + x] = (uint16_t)(((int)(r * 31.0f) << 11) | ((int)(g * 63.0f) << 5) | (int)(b * 31.0f));
            /* veins sit slightly below the polished surface; fine grain on top */
            h[y * MARBLE + x] = -0.30f * vein + 0.12f * fbm(u, v, 32, 3, 13);
        }
    }

    /* Height -> normal -> PowerVR bump texel: high byte elevation S (0..pi/2),
       low byte rotation R (0..2pi), both in the texture's (u, v) frame. */
    const float strength = 6.0f;
    for(int y = 0; y < MARBLE; y++) {
        for(int x = 0; x < MARBLE; x++) {
            int xl = (x + MARBLE - 1) % MARBLE, xr = (x + 1) % MARBLE;
            int yu = (y + MARBLE - 1) % MARBLE, yd = (y + 1) % MARBLE;
            float dx = (h[y * MARBLE + xr] - h[y * MARBLE + xl]) * 0.5f * strength;
            float dy = (h[yd * MARBLE + x] - h[yu * MARBLE + x]) * 0.5f * strength;
            float nx = -dx, ny = -dy, nz = 1.0f;
            float inv = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
            nx *= inv; ny *= inv; nz *= inv;
            float sang = asinf(nz) / (0.5f * F_PI);
            float rang = atan2f(ny, nx);
            if(rang < 0.0f) rang += 2.0f * F_PI;
            int S = (int)(sang * 255.0f), R = (int)(rang / (2.0f * F_PI) * 255.0f);
            bump[y * MARBLE + x] = (uint16_t)((S << 8) | (R & 255));
        }
    }

    marble_tex = pvr_mem_malloc(MARBLE * MARBLE * 2);
    marble_bump = pvr_mem_malloc(MARBLE * MARBLE * 2);
    pvr_txr_load_ex(col, marble_tex, MARBLE, MARBLE, PVR_TXRLOAD_16BPP);
    pvr_txr_load_ex(bump, marble_bump, MARBLE, MARBLE, PVR_TXRLOAD_16BPP);
    free(col);
    free(bump);
    free(h);
}

/* ------------------------------------------------------------------------ */
/* Engraved brass plaque: title rendered into a gold colour map and a bump  */
/* map with recessed letters, a bevelled rim and an engraved inner line.    */
/* ------------------------------------------------------------------------ */

#define PLAQUE_W 512
#define PLAQUE_H 64

/* 5x7 engraving font: each glyph is its character, then 7 rows of 5 bits. */
static const char *const font57[] = {
    "A01110100011000111111100011000110001", "B11110100011000111110100011000111110",
    "C01110100011000010000100001000101110", "D11110100011000110001100011000111110",
    "E11111100001000011110100001000011111", "F11111100001000011110100001000010000",
    "G01110100011000010111100011000101111", "H10001100011000111111100011000110001",
    "I01110001000010000100001000010001110", "J00111000100001000010000101001001100",
    "K10001100101010011000101001001010001", "L10000100001000010000100001000011111",
    "M10001110111010110101100011000110001", "N10001100011100110101100111000110001",
    "O01110100011000110001100011000101110", "P11110100011000111110100001000010000",
    "Q01110100011000110001101011001001101", "R11110100011000111110101001001010001",
    "S01111100001000001110000010000111110", "T11111001000010000100001000010000100",
    "U10001100011000110001100011000101110", "V10001100011000110001100010101000100",
    "W10001100011000110101101011010101010", "X10001100010101000100010101000110001",
    "Y10001100010101000100001000010000100", "Z11111000010001000100010001000011111",
    "001110100011001110101110011000101110", "100100011000010000100001000010001110",
    "201110100010000100010001000100011111", "311111000100010000010000011000101110",
    "400010001100101010010111110001000010", "511111100001111000001000011000101110",
    "600110010001000011110100011000101110", "711111000010001000100010000100001000",
    "801110100011000101110100011000101110", "901110100011000101111000010001001100",
    ",00000000000000000000011000010001000", "+00000001000010011111001000010000000",
    "-00000000000000011111000000000000000", ".00000000000000000000000000110001100",
};

static const char *glyph57(char ch) {
    for(size_t i = 0; i < sizeof(font57) / sizeof(font57[0]); i++)
        if(font57[i][0] == ch)
            return font57[i] + 1;
    return NULL;                                       /* space or unknown */
}

static void make_plaque(const char *title) {
    if(!pvr_ready)
        return;
    const int W = PLAQUE_W, H = PLAQUE_H;
    float *mask = calloc(W * H, sizeof(float));
    float *tmp = malloc(W * H * sizeof(float));
    float *h = malloc(W * H * sizeof(float));
    uint16_t *col = malloc(W * H * 2), *bump = malloc(W * H * 2);

    /* letters, as large as fits */
    int n = (int)strlen(title);
    int sc = n ? (W - 48) / (n * 6) : 5;
    if(sc > 6) sc = 6;
    if(sc < 2) sc = 2;
    if(7 * sc > H - 20) sc = (H - 20) / 7;
    int tw = n * 6 * sc - sc, x0 = (W - tw) / 2, y0 = (H - 7 * sc) / 2;
    for(int c = 0; c < n; c++) {
        const char *g = glyph57(title[c]);
        if(!g) continue;
        for(int gy = 0; gy < 7; gy++)
            for(int gx = 0; gx < 5; gx++)
                if(g[gy * 5 + gx] == '1')
                    for(int yy = 0; yy < sc; yy++)
                        for(int xx = 0; xx < sc; xx++)
                            mask[(y0 + gy * sc + yy) * W + x0 + c * 6 * sc + gx * sc + xx] = 1.0f;
    }
    /* soften twice with a 3x3 box: rounded, chiselled-looking strokes */
    for(int pass = 0; pass < 2; pass++) {
        for(int y = 0; y < H; y++)
            for(int x = 0; x < W; x++) {
                float sum = 0.0f;
                for(int dy = -1; dy <= 1; dy++)
                    for(int dx = -1; dx <= 1; dx++) {
                        int yy = y + dy, xx = x + dx;
                        if(yy >= 0 && yy < H && xx >= 0 && xx < W) sum += mask[yy * W + xx];
                    }
                tmp[y * W + x] = sum / 9.0f;
            }
        memcpy(mask, tmp, W * H * sizeof(float));
    }

    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            int d = x;                                 /* distance to the plate's edge */
            if(W - 1 - x < d) d = W - 1 - x;
            if(y < d) d = y;
            if(H - 1 - y < d) d = H - 1 - y;
            float rim = d < 5 ? d / 5.0f : 1.0f;       /* bevelled edge */
            float groove = (d >= 9 && d <= 10) ? 1.0f : 0.0f;  /* engraved border line */
            float m = mask[y * W + x];
            h[y * W + x] = 0.7f * rim - 0.5f * groove - 0.9f * m;

            /* brushed gold: horizontal streaks, darker in the cuts */
            float streak = 0.92f + 0.08f * ((hash3(y, 0, 99) & 255) / 255.0f)
                         + 0.03f * ((hash3(x >> 3, y, 98) & 255) / 255.0f);
            float r = 0.90f * streak, g = 0.70f * streak, b = 0.28f * streak;
            float k = 0.75f * m + 0.5f * groove;
            r += (0.40f - r) * k; g += (0.28f - g) * k; b += (0.09f - b) * k;
            if(r > 1.0f) r = 1.0f;
            col[y * W + x] = (uint16_t)(((int)(r * 31.0f) << 11) | ((int)(g * 63.0f) << 5) | (int)(b * 31.0f));
        }
    }

    const float strength = 3.0f;
    for(int y = 0; y < H; y++) {
        for(int x = 0; x < W; x++) {
            int xl = x > 0 ? x - 1 : x, xr = x < W - 1 ? x + 1 : x;
            int yu = y > 0 ? y - 1 : y, yd = y < H - 1 ? y + 1 : y;
            float dx = (h[y * W + xr] - h[y * W + xl]) * 0.5f * strength;
            float dy = (h[yd * W + x] - h[yu * W + x]) * 0.5f * strength;
            float nx = -dx, ny = -dy, nz = 1.0f;
            float inv = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
            nx *= inv; ny *= inv; nz *= inv;
            float rang = atan2f(ny, nx);
            if(rang < 0.0f) rang += 2.0f * F_PI;
            int S = (int)(asinf(nz) / (0.5f * F_PI) * 255.0f), R = (int)(rang / (2.0f * F_PI) * 255.0f);
            bump[y * W + x] = (uint16_t)((S << 8) | (R & 255));
        }
    }

    pvr_txr_load_ex(col, plaque_tex, W, H, PVR_TXRLOAD_16BPP);
    pvr_txr_load_ex(bump, plaque_bump, W, H, PVR_TXRLOAD_16BPP);
    free(mask); free(tmp); free(h); free(col); free(bump);
}

/* Hardware probe (-DDCSPLAT_PROBE): after each start-up step, ~1.5 s of
   known-good frames drawn exactly like KOS's plasma example (solid quads
   through pvr_prim): a full-screen colour per step and one white bar per
   step number. The step whose bars are the last to appear broke drawing. */
#ifdef DCSPLAT_PROBE
static pvr_poly_hdr_t probe_hdr;
static int probe_ready;
static void probe_vert(float x, float y, uint32_t col, int last) {
    static pvr_vertex_t v __attribute__((aligned(32)));
    v.flags = last ? PVR_CMD_VERTEX_EOL : PVR_CMD_VERTEX;
    v.x = x; v.y = y; v.z = 10.0f; v.u = 0.0f; v.v = 0.0f;
    v.argb = col; v.oargb = 0;
    pvr_prim(&v, sizeof(v));
}
static void probe_quad(float x, float y, float w, float h, uint32_t col) {
    probe_vert(x, y, col, 0);
    probe_vert(x + w, y, col, 0);
    probe_vert(x, y + h, col, 0);
    probe_vert(x + w, y + h, col, 1);
}
static void probe(int step) {
    static const uint32_t cols[10] = { 0xffc02020, 0xffe07010, 0xffc0b000, 0xff20a030, 0xff10a0b0,
                                       0xff2040d0, 0xff7030c0, 0xffc030a0, 0xff808080, 0xff604020 };
    if(!probe_ready) {
        pvr_poly_cxt_t c;
        pvr_poly_cxt_col(&c, PVR_LIST_OP_POLY);
        c.gen.culling = PVR_CULLING_NONE;
        pvr_poly_compile(&probe_hdr, &c);
        probe_ready = 1;
    }
    printf("probe step %d\n", step);
    uint64_t t0 = timer_ms_gettime64();
    while(timer_ms_gettime64() - t0 < 1500) {
        frame_wait();
        pvr_scene_begin();
        pvr_list_begin(PVR_LIST_OP_POLY);
        pvr_prim(&probe_hdr, sizeof(probe_hdr));
        probe_quad(0, 0, SCREEN_W, SCREEN_H, cols[step % 10]);
        for(int i = 0; i < step; i++)
            probe_quad(40 + i * 60, 190, 40, 100, 0xffffffff);
        pvr_list_finish();
        if(PT_LIST_ON) { pvr_list_begin(PVR_LIST_PT_POLY); pvr_list_finish(); }
        pvr_list_begin(PVR_LIST_TR_POLY);
        pvr_list_finish();
        pvr_scene_finish();
    }
}
#define PROBE(n) probe(n)
#else
#define PROBE(n) do { } while(0)
#endif

static void setup_pvr(void) {
    /* Hardware bisection switches (real console shows only an empty frame):
       DCSPLAT_PVR_DEFAULTS  KOS's default setup (no punch-through, 512 KB
                             vertex buffer, splats capped to fit)
       DCSPLAT_VBUF_ROUND    a 2 MB vertex buffer instead of 1.6 MB
       DCSPLAT_NO_PT         no punch-through list
       DCSPLAT_TR16          16-word translucent bins instead of 32 */
    pvr_init_params_t params = {
        /* opaque, opaque mod, translucent, translucent mod, punch-through */
        .opb_sizes = { OP_BINS, PVR_BINSIZE_0, TR_BINS, PVR_BINSIZE_0, PT_BINS },
        .vertex_buf_size = VBUF_SIZE,
        .opb_overflow_count = OVF_COUNT,
    };
    DIAG("pvr_init");
    pvr_init(&params);
    pvr_count_errors();
    DIAG("pvr_init done");
    PROBE(1);
    pvr_set_bg_color(SCENE_BG);

    make_gauss_texture();
    PROBE(2);

    pvr_sprite_cxt_t scxt;
    pvr_sprite_cxt_txr(&scxt, PVR_LIST_TR_POLY,
                       PVR_TXRFMT_ARGB4444 | PVR_TXRFMT_TWIDDLED,
                       gauss_size, gauss_size, gauss_tex, gauss_filter);
    scxt.txr.env = PVR_TXRENV_MODULATEALPHA;   /* texture alpha x splat colour */
    scxt.txr.uv_clamp = PVR_UVCLAMP_UV;
    scxt.gen.culling = PVR_CULLING_NONE;
    scxt.depth.write = PVR_DEPTHWRITE_DISABLE;
    pvr_sprite_compile(&hdr_plain, &scxt);
    scxt.gen.fog_type = PVR_FOG_TABLE;
    pvr_sprite_compile(&hdr_fog, &scxt);
    scxt.gen.fog_type = PVR_FOG_DISABLE;
    scxt.gen.specular = true;              /* adds the header's oargb to each pixel */
    pvr_sprite_compile(&hdr_spec, &scxt);

    pvr_poly_cxt_t cxt;

    pvr_poly_cxt_col(&cxt, PVR_LIST_OP_POLY);
    cxt.gen.culling = PVR_CULLING_NONE;
    cxt.gen.shading = false;
    pvr_poly_compile(&hud_hdr, &cxt);

    pvr_poly_cxt_col(&cxt, PVR_LIST_OP_POLY);
    cxt.gen.culling = PVR_CULLING_NONE;
    cxt.gen.shading = true;                /* gouraud */
    pvr_poly_compile(&case_op_hdr, &cxt);

    pvr_poly_cxt_col(&cxt, PVR_LIST_TR_POLY);
    cxt.gen.culling = PVR_CULLING_NONE;
    cxt.gen.shading = true;
    cxt.depth.write = PVR_DEPTHWRITE_DISABLE;
    pvr_poly_compile(&case_tr_hdr, &cxt);

    DIAG("marble textures");
    make_marble_textures();
    PROBE(3);
    pvr_poly_cxt_txr(&cxt, PVR_LIST_OP_POLY, PVR_TXRFMT_BUMP | PVR_TXRFMT_TWIDDLED,
                     MARBLE, MARBLE, marble_bump, PVR_FILTER_NONE);
    cxt.gen.culling = PVR_CULLING_NONE;
    cxt.gen.shading = true;
    cxt.gen.specular = true;               /* the offset colour carries the light direction */
    cxt.txr.env = PVR_TXRENV_DECAL;
    pvr_poly_compile(&plinth_bump_hdr, &cxt);

    pvr_poly_cxt_txr(&cxt, PVR_LIST_PT_POLY, PVR_TXRFMT_RGB565 | PVR_TXRFMT_TWIDDLED,
                     MARBLE, MARBLE, marble_tex, PVR_FILTER_BILINEAR);
    cxt.gen.culling = PVR_CULLING_NONE;
    cxt.gen.shading = true;
    cxt.txr.env = PVR_TXRENV_MODULATE;     /* marble x light falloff */
    cxt.blend.src = PVR_BLEND_DESTCOLOR;   /* ... x the bump intensity already drawn */
    cxt.blend.dst = PVR_BLEND_ZERO;
    cxt.depth.comparison = PVR_DEPTHCMP_GEQUAL;
    pvr_poly_compile(&plinth_col_hdr, &cxt);

    plaque_tex = pvr_mem_malloc(PLAQUE_W * PLAQUE_H * 2);
    plaque_bump = pvr_mem_malloc(PLAQUE_W * PLAQUE_H * 2);
    pvr_poly_cxt_txr(&cxt, PVR_LIST_OP_POLY, PVR_TXRFMT_BUMP | PVR_TXRFMT_TWIDDLED,
                     PLAQUE_W, PLAQUE_H, plaque_bump, PVR_FILTER_NONE);
    cxt.gen.culling = PVR_CULLING_NONE;
    cxt.gen.shading = true;
    cxt.gen.specular = true;
    cxt.txr.env = PVR_TXRENV_DECAL;
    cxt.txr.uv_clamp = PVR_UVCLAMP_UV;
    pvr_poly_compile(&plaque_bump_hdr, &cxt);
    pvr_poly_cxt_txr(&cxt, PVR_LIST_PT_POLY, PVR_TXRFMT_RGB565 | PVR_TXRFMT_TWIDDLED,
                     PLAQUE_W, PLAQUE_H, plaque_tex, PVR_FILTER_BILINEAR);
    cxt.gen.culling = PVR_CULLING_NONE;
    cxt.gen.shading = true;
    cxt.txr.env = PVR_TXRENV_MODULATE;
    cxt.txr.uv_clamp = PVR_UVCLAMP_UV;
    cxt.blend.src = PVR_BLEND_DESTCOLOR;
    cxt.blend.dst = PVR_BLEND_ZERO;
    cxt.depth.comparison = PVR_DEPTHCMP_GEQUAL;
    pvr_poly_compile(&plaque_col_hdr, &cxt);
    /* logo: disc with a 2-texel anti-aliased edge; wordmark from the romdisk */
    {
        static uint16_t disc[64 * 64];
        for(int y = 0; y < 64; y++)
            for(int x = 0; x < 64; x++) {
                float u = (x + 0.5f) / 32.0f - 1.0f, v = (y + 0.5f) / 32.0f - 1.0f;
                float a = (1.0f - sqrtf(u * u + v * v)) * 16.0f;
                if(a < 0.0f) a = 0.0f;
                if(a > 1.0f) a = 1.0f;
                disc[y * 64 + x] = (uint16_t)(((int)(a * 15.0f + 0.5f) << 12) | 0x0fff);
            }
        disc_tex = pvr_mem_malloc(64 * 64 * 2);
        pvr_txr_load_ex(disc, disc_tex, 64, 64, PVR_TXRLOAD_16BPP);
        word_tex = pvr_mem_malloc(WORD_W * WORD_H * 2);
        uint16_t *word = malloc(WORD_W * WORD_H * 2);
        FILE *f = fopen(asset_path("logo.tex"), "rb");
        if(f && fread(word, 2, WORD_W * WORD_H, f) == WORD_W * WORD_H)
            pvr_txr_load_ex(word, word_tex, WORD_W, WORD_H, PVR_TXRLOAD_16BPP);
        else
            warn("LOGO.TEX MISSING");
        if(f) fclose(f);
        free(word);

        pvr_sprite_cxt_t lc;
        pvr_sprite_cxt_txr(&lc, PVR_LIST_TR_POLY, PVR_TXRFMT_ARGB4444 | PVR_TXRFMT_TWIDDLED,
                           64, 64, disc_tex, PVR_FILTER_BILINEAR);
        lc.txr.env = PVR_TXRENV_MODULATEALPHA;
        lc.txr.uv_clamp = PVR_UVCLAMP_UV;
        lc.gen.culling = PVR_CULLING_NONE;
        lc.depth.write = PVR_DEPTHWRITE_DISABLE;
        pvr_sprite_compile(&hdr_disc, &lc);
        pvr_sprite_cxt_txr(&lc, PVR_LIST_TR_POLY, PVR_TXRFMT_ARGB4444 | PVR_TXRFMT_TWIDDLED,
                           WORD_W, WORD_H, word_tex, PVR_FILTER_BILINEAR);
        lc.txr.env = PVR_TXRENV_MODULATEALPHA;
        lc.txr.uv_clamp = PVR_UVCLAMP_UV;
        lc.gen.culling = PVR_CULLING_NONE;
        lc.depth.write = PVR_DEPTHWRITE_DISABLE;
        pvr_sprite_compile(&hdr_word, &lc);
    }
    pvr_ready = 1;
    if(has_case)
        make_plaque(scene_title);
    apply_fog();
    PROBE(4);
}

/* Switch between 640x480 and 320x240: the PVR is shut down, the video mode
   changed, and everything in VRAM made again. */
static void set_resolution(int low) {
    if(low == lowres)
        return;
    pvr_shutdown();
    vid_set_mode(low ? DM_320x240 : DM_640x480, PM_RGB565);
    lowres = low;
    res_scale = low ? 0.5f : 1.0f;
    note_event("RES %d", low ? 320 : 640);
    setup_pvr();
    pvr_set_bg_color(SCENE_BG);
    printf("dcsplat: %dx%d\n", low ? 320 : 640, low ? 240 : 480);
}

/* Fog for the headlamp modes: black fog that starts just in front of the
   scene and swallows everything beyond it, so only what is near the camera
   stays lit. Costs the PowerVR nothing extra. */
static void apply_fog(void) {
    if(!pvr_ready)
        return;
    float d = cam_default[2];
    pvr_fog_table_color(1.0f, 0.02f, 0.02f, 0.05f);
    pvr_fog_table_linear(0.7f * d, 2.2f * d);
}

/* ------------------------------------------------------------------------ */
/* Splat rendering                                                           */
/* ------------------------------------------------------------------------ */

static inline void emit_oc(float x, float y, float z, float u, float v,
                           uint32_t col, uint32_t ocol, uint32_t flags) {
    pvr_vertex_t *vt = DR_TARGET();
    vt->flags = flags;
    vt->x = x;
    vt->y = y;
    vt->z = z;
    vt->u = u;
    vt->v = v;
    vt->argb = col;
    vt->oargb = ocol;
    DR_COMMIT(vt);
}

static inline void emit(float x, float y, float z, float u, float v,
                        uint32_t col, uint32_t flags) {
    emit_oc(x, y, z, u, v, col, 0, flags);
}

/* Camera basis and view matrix, shared by the splats and the polygons. */
static float cam_eye[3], cam_r[3], cam_u[3], cam_f[3];

static void camera_setup(void) {
    /* Camera basis. */
    float ce = cosf(cam_el), se = sinf(cam_el);
    float ca = cosf(cam_az), sa = sinf(cam_az);
    float ex = cam_dist * ce * sa;
    float ey = cam_ty + cam_dist * se;
    float ez = cam_dist * ce * ca;
    /* forward = normalize(target - eye) */
    float fx = -ce * sa, fy = -se, fz = -ce * ca;
    /* right = normalize(forward x worldUp) */
    float rx = -fz, ry = 0.0f, rz = fx;
    float rl = 1.0f / sqrtf(rx * rx + rz * rz);
    rx *= rl; rz *= rl;
    /* up = right x forward */
    float ux = ry * fz - rz * fy;
    float uy = rz * fx - rx * fz;
    float uz = rx * fy - ry * fx;

    /* World -> camera matrix into the SH-4's XMTRX, so each splat centre is
       transformed by a single ftrv. matrix_t is column-major for ftrv. */
    static matrix_t view __attribute__((aligned(32)));
    view[0][0] = rx; view[0][1] = ux; view[0][2] = fx; view[0][3] = 0.0f;
    view[1][0] = ry; view[1][1] = uy; view[1][2] = fy; view[1][3] = 0.0f;
    view[2][0] = rz; view[2][1] = uz; view[2][2] = fz; view[2][3] = 0.0f;
    view[3][0] = -(rx * ex + ry * ey + rz * ez);
    view[3][1] = -(ux * ex + uy * ey + uz * ez);
    view[3][2] = -(fx * ex + fy * ey + fz * ez);
    view[3][3] = 1.0f;
    mat_load(&view);
    cam_eye[0] = ex; cam_eye[1] = ey; cam_eye[2] = ez;
    cam_r[0] = rx; cam_r[1] = ry; cam_r[2] = rz;
    cam_u[0] = ux; cam_u[1] = uy; cam_u[2] = uz;
    cam_f[0] = fx; cam_f[1] = fy; cam_f[2] = fz;
}

/* A glowing dot (core + halo) where the light is. Uses XMTRX, so call it
   while the view matrix is still loaded. */
static void emit_round_sprite(const uint32_t *hs, float sx, float sy, float iz,
                              float r, uint32_t col) {
    uint32_t *h = (uint32_t *)DR_TARGET();
    h[0] = hs[0]; h[1] = hs[1]; h[2] = hs[2]; h[3] = hs[3];
    h[4] = col; h[5] = 0; h[6] = 0; h[7] = 0;
    DR_COMMIT(h);
    union { float f; uint32_t u; } *q = DR_TARGET();
    q[0].u = PVR_CMD_VERTEX_EOL;
    q[1].f = sx - r; q[2].f = sy - r; q[3].f = iz;
    q[4].f = sx + r; q[5].f = sy - r; q[6].f = iz;
    q[7].f = sx + r;
    DR_COMMIT(q);
    q = DR_TARGET();
    q[0].f = sy + r; q[1].f = iz; q[2].f = sx - r; q[3].f = sy + r;
    q[4].u = 0; q[5].u = 0x00000000; q[6].u = 0x3f800000; q[7].u = 0x3f803f80;
    DR_COMMIT(q);
}

/* The marker's depth (1/z), or 0 if it's behind the camera. */
static float light_marker_iz(void) {
    float x = light_pos[0], y = light_pos[1], z = light_pos[2];
    mat_trans_single3_nodiv(x, y, z);
    return z < 0.25f ? 0.0f : frsqrt(z * z);
}

static void draw_light_marker(void) {
    float x = light_pos[0], y = light_pos[1], z = light_pos[2];
    mat_trans_single3_nodiv(x, y, z);
    if(z < 0.25f)
        return;
    float iz = frsqrt(z * z), fiz = focal * iz;
    float sx = SCREEN_W * 0.5f + fiz * x, sy = SCREEN_H * 0.5f - fiz * y;
    float r = fiz * 0.03f * cam_default[2];
    const uint32_t *hs = (const uint32_t *)&hdr_plain;
    emit_round_sprite(hs, sx, sy, iz, r * 4.0f, 0x50ffd080);  /* halo */
    emit_round_sprite(hs, sx, sy, iz, r, 0xffffffe0);         /* core */
}

static void emit_presorted(int n, float izmin, float izmax, uint32_t h0, uint32_t h1,
                           uint32_t h2, uint32_t h3, float light_iz);

static inline __attribute__((always_inline)) void render_splats_mode(const int mode, const int scan,
                                                                     const int presort) {

    const float cx = SCREEN_W * 0.5f, cy = SCREEN_H * 0.5f;
    const float k = sigma_k * size_mul[size_mode];   /* quad half-size in sigmas */
    const uint32_t auv = spr_auv, buv = spr_buv, cuv = spr_cuv;
    const float max_r = 220.0f * res_scale;          /* skip splats this big: fill-rate killers */
    const pvr_sprite_hdr_t *hdr =
        (mode == LIGHT_FOG || mode == LIGHT_DIFFUSE_FOG) ? &hdr_fog :
        (mode == LIGHT_GLOW) ? &hdr_spec : &hdr_plain;
    const uint32_t *hsrc = (const uint32_t *)hdr;
    const float lpx = light_pos[0], lpy = light_pos[1], lpz = light_pos[2];
    const float lr2 = light_range2;
    const float band = scan_band, inv_band = 1.0f / scan_band;
    const uint32_t h0 = hsrc[0], h1 = hsrc[1], h2 = hsrc[2], h3 = hsrc[3];
    int drawn = 0;
    float izmin = 1e30f, izmax = 0.0f;

    pvr_list_begin(PVR_LIST_TR_POLY);
    if(presort && has_case && show_case)
        draw_glass(1);                               /* panes behind the object first */

    const splat_t *s = splats;
    const int limit = draw_count < detail_cap ? draw_count : detail_cap;
    for(int i = 0; i < limit; i++, s++) {
        __builtin_prefetch(s + 2);
        __builtin_prefetch((const char *)(s + 2) + 32);

        if(scan && s->py > clip_y)
            continue;                                /* not scanned in yet */
        float xc = s->px, yc = s->py, zc = s->pz;
        mat_trans_single3_nodiv(xc, yc, zc);
        if(zc < 0.25f)
            continue;

        float iz = frsqrt(zc * zc);                  /* 1/z without fdiv */
        float fiz = focal * iz;
        float sx = cx + fiz * xc;
        float sy = cy - fiz * yc;
        if(sx < -max_r || sx > SCREEN_W + max_r || sy < -max_r || sy > SCREEN_H + max_r)
            continue;

        /* Rotate the covariance factor's columns into camera space (ftrv with
           w = 0 ignores the translation), then apply the perspective
           Jacobian: each column becomes a 2D vector g, and
           Sigma2D = fiz^2 * sum(g g^T). */
        float px = xc * iz, py = yc * iz;
        float ax0 = s->m[0][0], ay0 = s->m[0][1], az0 = s->m[0][2];
        float ax1 = s->m[1][0], ay1 = s->m[1][1], az1 = s->m[1][2];
        float ax2 = s->m[2][0], ay2 = s->m[2][1], az2 = s->m[2][2];
        mat_trans_normal3(ax0, ay0, az0);
        mat_trans_normal3(ax1, ay1, az1);
        mat_trans_normal3(ax2, ay2, az2);
        float g00 = ax0 - px * az0, g10 = py * az0 - ay0;
        float g01 = ax1 - px * az1, g11 = py * az1 - ay1;
        float g02 = ax2 - px * az2, g12 = py * az2 - ay2;
        float f2 = fiz * fiz;
        /* plus the usual 0.3 px^2 low-pass so splats never vanish */
        float A = f2 * (g00 * g00 + g01 * g01 + g02 * g02) + 0.3f;
        float B = f2 * (g00 * g10 + g01 * g11 + g02 * g12);
        float C = f2 * (g10 * g10 + g11 * g11 + g12 * g12) + 0.3f;

        /* Eigen-decomposition of [[A B][B C]]; sqrt(x) = x * fsrra(x). */
        float mid = 0.5f * (A + C);
        float hd = 0.5f * (A - C);
        float rr = hd * hd + B * B + 1e-12f;
        float r = rr * frsqrt(rr);
        float l1 = mid + r;
        float l2 = mid - r;
        if(l2 < 0.1f) l2 = 0.1f;

        float r1 = k * l1 * frsqrt(l1);
        if(r1 > max_r)
            continue;
        float r2 = k * l2 * frsqrt(l2);
        if(r1 > splat_clamp_r) {                     /* shrink the biggest (self-test) */
            r2 *= splat_clamp_r / r1;
            r1 = splat_clamp_r;
        }

        float vx = B, vy = l1 - A;
        float len2 = vx * vx + vy * vy;
        if(len2 > 1e-12f) {
            float inv = frsqrt(len2);
            vx *= inv; vy *= inv;
        }
        else {
            vx = 1.0f; vy = 0.0f;                    /* axis-aligned with A >= C */
        }

        float ax = vx * r1, ay = vy * r1;            /* major axis */
        float bx = -vy * r2, by = vx * r2;           /* minor axis */

        float ext_x = fabsf(ax) + fabsf(bx);
        float ext_y = fabsf(ay) + fabsf(by);
        if(sx + ext_x < 0.0f || sx - ext_x > SCREEN_W ||
           sy + ext_y < 0.0f || sy - ext_y > SCREEN_H)
            continue;

        uint32_t col = s->argb, spec = 0;
        if(mode == LIGHT_GLOW) {
            /* Additive warm glow in the offset colour: no normals, ~10 ops. */
            float lx = lpx - s->px, ly = lpy - s->py, lz = lpz - s->pz;
            float d2 = lx * lx + ly * ly + lz * lz + 1e-4f;
            float ia = frsqrt(lr2 + d2);
            float atten = lr2 * ia * ia;             /* r^2 / (r^2 + d^2) */
            int g = (int)(atten * atten * atten * 190.0f);
            spec = (g << 16) | ((g * 210 >> 8) << 8) | (g * 140 >> 8);
        }
        if(mode == LIGHT_DIFFUSE || mode == LIGHT_DIFFUSE_FOG)
            col = lit_cols[i];                       /* from update_lighting() */
        if(scan) {
            float below = clip_y - s->py;
            if(below < band) {                       /* glow just under the scan plane */
                int t = (int)((1.0f - below * inv_band) * 230.0f);
                uint32_t r = (col >> 16) & 255, g = (col >> 8) & 255, b = col & 255;
                r += ((140 - (int)r) * t) >> 8;
                g += ((255 - (int)g) * t) >> 8;
                b += ((255 - (int)b) * t) >> 8;
                col = (col & 0xff000000) | (r << 16) | (g << 8) | b;
            }
        }

        if(presort) {                                /* keep it for the depth sort */
            sorted_splat_t *r = &sort_recs[drawn++];
            r->sx = sx; r->sy = sy; r->iz = iz;
            r->ax = ax; r->ay = ay; r->bx = bx; r->by = by;
            r->col = col; r->spec = spec;
            if(iz < izmin) izmin = iz;
            if(iz > izmax) izmax = iz;
            continue;
        }

        /* One sprite per splat: a 32-byte header carrying the splat's colour,
           then the 64-byte parallelogram (A, B, C; D is implied). */
        uint32_t *h = (uint32_t *)DR_TARGET();
        h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3;
        h[4] = col; h[5] = spec; h[6] = 0; h[7] = 0;
        DR_COMMIT(h);

        union { float f; uint32_t u; } *q = DR_TARGET();
        q[0].u = PVR_CMD_VERTEX_EOL;
        q[1].f = sx - ax - bx; q[2].f = sy - ay - by; q[3].f = iz;   /* A: uv (0,0) */
        q[4].f = sx + ax - bx; q[5].f = sy + ay - by; q[6].f = iz;   /* B: uv (1,0) */
        q[7].f = sx + ax + bx;                                       /* C: uv (1,1) */
        DR_COMMIT(q);

        q = DR_TARGET();
        q[0].f = sy + ay + by; q[1].f = iz;
        q[2].f = sx - ax + bx; q[3].f = sy - ay + by;                /* D: uv (0,1) */
        q[4].u = 0;
        q[5].u = auv;                                                /* A uv (0,0) at 2.5 sigma */
        q[6].u = buv;                                                /* B uv (1,0) */
        q[7].u = cuv;                                                /* C uv (1,1) */
        DR_COMMIT(q);
        drawn++;
    }

    const int marker = mode != LIGHT_OFF && mode != LIGHT_FOG;
    if(presort)
        emit_presorted(drawn, izmin, izmax, h0, h1, h2, h3, marker ? light_marker_iz() : 0.0f);
    else if(marker)
        draw_light_marker();                         /* autosort puts it in its place */
    if(has_case && show_case)
        draw_glass(presort ? 2 : 0);                 /* presort: the facing panes last */
    if(trans_state != TRANS_NONE)
        draw_scan_plane();
    draw_watermark(watermark_time);
    pvr_list_finish();
    last_drawn = drawn;
}

/* ------------------------------------------------------------------------ */
/* Polygons: the glass display case and its plinth                          */
/* ------------------------------------------------------------------------ */

#define NEAR_Z 0.3f
typedef struct { float x, y, z, u, v; uint32_t c, oc; } pv_t;   /* camera-space vertex */

static uint32_t lerp_argb(uint32_t a, uint32_t b, float t) {
    uint32_t out = 0;
    for(int sh = 0; sh < 32; sh += 8) {
        float ca = (float)((a >> sh) & 255), cb = (float)((b >> sh) & 255);
        out |= (uint32_t)(ca + (cb - ca) * t) << sh;
    }
    return out;
}

/* Transform world-space polygon corners into camera space (XMTRX holds the
   view), clip against the near plane, project and emit it as one strip. The
   polygon header must already have been sent. uv and ocol may be NULL. */
static void draw_poly_ex(const float (*w)[3], const float (*uv)[2], const uint32_t *col,
                         const uint32_t *ocol, int n) {
    pv_t wv[12], in[12], out[16];
    int m = 0, nw = 0;
    /* world space: keep the part below the scan plane (transitions) */
    for(int i = 0; i < n; i++) {
        const pv_t p = { w[i][0], w[i][1], w[i][2], uv ? uv[i][0] : 0.0f, uv ? uv[i][1] : 0.0f,
                         col[i], ocol ? ocol[i] : 0 };
        int j = (i + 1) % n;
        const pv_t q = { w[j][0], w[j][1], w[j][2], uv ? uv[j][0] : 0.0f, uv ? uv[j][1] : 0.0f,
                         col[j], ocol ? ocol[j] : 0 };
        int pin = p.y <= clip_y, qin = q.y <= clip_y;
        if(pin) wv[nw++] = p;
        if(pin != qin) {
            float t = (clip_y - p.y) / (q.y - p.y);
            pv_t c = { p.x + (q.x - p.x) * t, clip_y, p.z + (q.z - p.z) * t,
                       p.u + (q.u - p.u) * t, p.v + (q.v - p.v) * t,
                       lerp_argb(p.c, q.c, t), t < 0.5f ? p.oc : q.oc };
            wv[nw++] = c;
        }
    }
    if(nw < 3)
        return;
    n = nw;
    for(int i = 0; i < n; i++) {
        float x = wv[i].x, y = wv[i].y, z = wv[i].z;
        mat_trans_single3_nodiv(x, y, z);
        in[i] = wv[i];
        in[i].x = x; in[i].y = y; in[i].z = z;
    }
    for(int i = 0; i < n; i++) {                       /* Sutherland-Hodgman, one plane */
        const pv_t *p = &in[i], *q = &in[(i + 1) % n];
        int pin = p->z >= NEAR_Z, qin = q->z >= NEAR_Z;
        if(pin) out[m++] = *p;
        if(pin != qin) {
            float t = (NEAR_Z - p->z) / (q->z - p->z);
            pv_t c = { p->x + (q->x - p->x) * t, p->y + (q->y - p->y) * t, NEAR_Z,
                       p->u + (q->u - p->u) * t, p->v + (q->v - p->v) * t,
                       lerp_argb(p->c, q->c, t), t < 0.5f ? p->oc : q->oc };
            out[m++] = c;
        }
    }
    if(m < 3)
        return;
    /* convex polygon as a zig-zag strip: 0, 1, m-1, 2, m-2, ... */
    int order[16], k = 0, lo = 1, hi = m - 1;
    order[k++] = 0;
    while(lo <= hi) {
        order[k++] = lo++;
        if(lo <= hi) order[k++] = hi--;
    }
    for(int i = 0; i < k; i++) {
        const pv_t *v = &out[order[i]];
        float iz = 1.0f / v->z;
        emit_oc(SCREEN_W * 0.5f + focal * v->x * iz, SCREEN_H * 0.5f - focal * v->y * iz, iz,
                v->u, v->v, v->c, v->oc, i == k - 1 ? PVR_CMD_VERTEX_EOL : PVR_CMD_VERTEX);
    }
}

static void draw_poly(const float (*w)[3], const uint32_t *col, int n) {
    draw_poly_ex(w, NULL, col, NULL, n);
}

/* Box corner i: bit 0 = x, bit 1 = y, bit 2 = z (0 = lo, 1 = hi). */
static void box_corners(const float lo[3], const float hi[3], float c[8][3]) {
    for(int i = 0; i < 8; i++) {
        c[i][0] = (i & 1) ? hi[0] : lo[0];
        c[i][1] = (i & 2) ? hi[1] : lo[1];
        c[i][2] = (i & 4) ? hi[2] : lo[2];
    }
}

/* Faces (corner indices) with their outward normals; bottom face last. */
static const int box_faces[6][4] = {
    {0, 4, 6, 2}, {1, 3, 7, 5}, {2, 6, 7, 3}, {0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}
};
static const float box_normals[6][3] = {
    {-1, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}, {0, -1, 0}
};

static uint32_t pack_rgb(float r, float g, float b, uint32_t a) {
    int ri = (int)(r * 255.0f), gi = (int)(g * 255.0f), bi = (int)(b * 255.0f);
    if(ri > 255) ri = 255;
    if(gi > 255) gi = 255;
    if(bi > 255) bi = 255;
    if(ri < 0) ri = 0;
    if(gi < 0) gi = 0;
    if(bi < 0) bi = 0;
    return (a << 24) | ((uint32_t)ri << 16) | ((uint32_t)gi << 8) | (uint32_t)bi;
}

/* How strongly the moving light reaches world point p (0 when the light is
   off), and the unit vector towards it. */
static float light_at(const float *p, float *l) {
    float lx = light_pos[0] - p[0], ly = light_pos[1] - p[1], lz = light_pos[2] - p[2];
    float d2 = lx * lx + ly * ly + lz * lz + 1e-4f;
    float inv = 1.0f / sqrtf(d2);
    l[0] = lx * inv; l[1] = ly * inv; l[2] = lz * inv;
    return light_range2 / (light_range2 + d2);
}

static int light_is_moving(void) {
    return light_mode != LIGHT_OFF && light_mode != LIGHT_FOG;
}

/* Marble plinth with PowerVR hardware bump mapping, in two passes:
     pass 0 (opaque list): the bump texture. Each texel holds a surface
       direction (elevation S, rotation R); each vertex's offset colour holds
       the light direction in the face's texture frame (pvr_pack_bump). The
       PowerVR writes intensity = (1-h) + h * (N . L) per pixel.
     pass 1 (punch-through list): the marble colour, multiplied onto that
       (blend DESTCOLOR x ZERO) and scaled by the light's falloff.
   The PowerVR then depth-tests every splat against the plinth. */
/* One bump-mapped quad: w are the corners in uv order (0,0) (1,0) (1,1) (0,1)
   or any world-space quad with uv given; n its normal, ud/vd the world
   directions of the texture's u and v axes. Pass 0 writes the bump
   intensity, pass 1 the colour, scaled by `shine`. */
/* One bump-mapped convex polygon of nv corners (in order) with uv given;
   n its normal, ud/vd the world directions of the texture's u and v axes.
   Pass 0 writes the bump intensity, pass 1 the colour, scaled by `shine`. */
static void bumped_poly(const float (*w)[3], const float (*uv)[2], int nv, const float *n,
                        const float *ud, const float *vd, int pass, float shine) {
    const int lit = light_is_moving();
    float mid[3] = { 0, 0, 0 }, lc[3];
    for(int v = 0; v < nv; v++)
        for(int a = 0; a < 3; a++) mid[a] += w[v][a] / nv;
    /* light rotation Q around the normal, from the centre so it never wraps */
    if(lit) light_at(mid, lc);
    else { lc[0] = 0.45f; lc[1] = 0.80f; lc[2] = 0.40f; }
    float q = atan2f(lc[0] * vd[0] + lc[1] * vd[1] + lc[2] * vd[2],
                     lc[0] * ud[0] + lc[1] * ud[1] + lc[2] * ud[2]);
    if(q < 0.0f) q += 2.0f * F_PI;

    uint32_t col[8], oc[8];
    for(int v = 0; v < nv; v++) {
        float l[3], bright;
        if(lit) {
            bright = 0.40f + 1.6f * light_at(w[v], l);
        }
        else {
            l[0] = 0.45f; l[1] = 0.80f; l[2] = 0.40f;    /* studio key light */
            bright = 1.0f;
        }
        float d = n[0] * l[0] + n[1] * l[1] + n[2] * l[2];
        if(d < 0.0f) d = 0.0f;
        if(d > 1.0f) d = 1.0f;
        if(pass == 0) {
            col[v] = 0;
            oc[v] = pvr_pack_bump(0.8f, asinf(d), q);    /* light elevation, rotation */
        }
        else {
            bright *= shine;
            col[v] = pack_rgb(bright, bright, bright, 255);
            oc[v] = 0;
        }
    }
    draw_poly_ex(w, uv, col, oc, nv);
}

/* Octagon in the xz plane: rectangle [ax,bx] x [az,bz] with corners cut by k. */
static void octagon(float ax, float bx, float az, float bz, float k, float y, float o[8][3]) {
    const float x[8] = { ax + k, bx - k, bx, bx, bx - k, ax + k, ax, ax };
    const float z[8] = { az, az, az + k, bz - k, bz, bz, bz - k, az + k };
    for(int i = 0; i < 8; i++) { o[i][0] = x[i]; o[i][1] = y; o[i][2] = z[i]; }
}

/* A plinth face from its corners: outward normal (away from the plinth's
   centre line), texture axes along its first edge, uv in world units. */
static void plinth_face(const float (*w)[3], int nv, int pass, float tile) {
    float e1[3], e2[3], n[3], ud[3], vd[3];
    for(int a = 0; a < 3; a++) { e1[a] = w[1][a] - w[0][a]; e2[a] = w[nv - 1][a] - w[0][a]; }
    n[0] = e1[1] * e2[2] - e1[2] * e2[1];
    n[1] = e1[2] * e2[0] - e1[0] * e2[2];
    n[2] = e1[0] * e2[1] - e1[1] * e2[0];
    float cx = 0, cy = 0, cz = 0;
    for(int v = 0; v < nv; v++) { cx += w[v][0] / nv; cy += w[v][1] / nv; cz += w[v][2] / nv; }
    float out = (cx - 0.5f * (plinth_lo[0] + plinth_hi[0])) * n[0]
              + (cy - plinth_lo[1]) * n[1]
              + (cz - 0.5f * (plinth_lo[2] + plinth_hi[2])) * n[2];
    float nl = 1.0f / sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if(out < 0.0f) nl = -nl;
    float l1 = 1.0f / sqrtf(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    for(int a = 0; a < 3; a++) { n[a] *= nl; ud[a] = e1[a] * l1; }
    vd[0] = n[1] * ud[2] - n[2] * ud[1];               /* v = n x u, in the face */
    vd[1] = n[2] * ud[0] - n[0] * ud[2];
    vd[2] = n[0] * ud[1] - n[1] * ud[0];
    float uv[8][2];
    for(int v = 0; v < nv; v++) {
        uv[v][0] = (w[v][0] * ud[0] + w[v][1] * ud[1] + w[v][2] * ud[2]) / tile;
        uv[v][1] = (w[v][0] * vd[0] + w[v][1] * vd[1] + w[v][2] * vd[2]) / tile;
    }
    bumped_poly(w, (const float (*)[2])uv, nv, n, ud, vd, pass, 1.0f);
}

/* Marble plinth: an octagonal prism (vertical edges chamfered at 45 degrees)
   with a 45-degree bevel around the top edge up to an inset top face. */
static void draw_plinth(int pass) {
    const float c = plinth_chamfer;
    const float ax = plinth_lo[0], bx = plinth_hi[0], az = plinth_lo[2], bz = plinth_hi[2];
    const float y0 = plinth_lo[1], y1 = plinth_hi[1], ym = y1 - c;
    const float tile = 0.85f * fmaxf(bx - ax, bz - az);
    float lo8[8][3], mid8[8][3], top8[8][3];
    octagon(ax, bx, az, bz, c, y0, lo8);
    octagon(ax, bx, az, bz, c, ym, mid8);
    /* inset by c; corner cut c*(sqrt2 - 1) keeps the corner bevels at 45 degrees */
    octagon(ax + c, bx - c, az + c, bz - c, c * 0.41421356f, y1, top8);

    if(pass == 0)
        pvr_prim(&plinth_bump_hdr, sizeof(plinth_bump_hdr));
    else
        pvr_prim(&plinth_col_hdr, sizeof(plinth_col_hdr));
    for(int i = 0; i < 8; i++) {
        int j = (i + 1) & 7;
        const float side[4][3] = {
            { lo8[i][0], lo8[i][1], lo8[i][2] }, { lo8[j][0], lo8[j][1], lo8[j][2] },
            { mid8[j][0], mid8[j][1], mid8[j][2] }, { mid8[i][0], mid8[i][1], mid8[i][2] } };
        plinth_face(side, 4, pass, tile);
        const float bevel[4][3] = {
            { mid8[i][0], mid8[i][1], mid8[i][2] }, { mid8[j][0], mid8[j][1], mid8[j][2] },
            { top8[j][0], top8[j][1], top8[j][2] }, { top8[i][0], top8[i][1], top8[i][2] } };
        plinth_face(bevel, 4, pass, tile);
    }
    plinth_face((const float (*)[3])top8, 8, pass, tile);

    /* the engraved brass plaques, front and back */
    static const float puv[4][2] = { {0, 0}, {1, 0}, {1, 1}, {0, 1} };
    static const float down[3] = { 0, -1, 0 };
    if(pass == 0)
        pvr_prim(&plaque_bump_hdr, sizeof(plaque_bump_hdr));
    else
        pvr_prim(&plaque_col_hdr, sizeof(plaque_col_hdr));
    for(int k = 0; k < 2; k++) {
        const float (*fr)[3] = (const float (*)[3])plaque_pts[k];
        const float (*bk)[3] = (const float (*)[3])plaque_back[k];
        bumped_poly(fr, puv, 4, plaque_n[k], plaque_right[k], down, pass, 1.15f);

        /* edge strips back to the stone: top, right, bottom, left. They
           sample the flat gold rim of the plaque texture (a row for the
           horizontal strips, a column for the vertical ones). */
        const float rim_u = 7.0f / PLAQUE_W, rim_v = 7.0f / PLAQUE_H;
        for(int e = 0; e < 4; e++) {
            int a0 = e, a1 = (e + 1) & 3;
            const float w[4][3] = {
                { fr[a0][0], fr[a0][1], fr[a0][2] }, { fr[a1][0], fr[a1][1], fr[a1][2] },
                { bk[a1][0], bk[a1][1], bk[a1][2] }, { bk[a0][0], bk[a0][1], bk[a0][2] } };
            float uv[4][2];
            for(int v = 0; v < 4; v++) {
                const float *src = puv[v < 2 ? (v == 0 ? a0 : a1) : (v == 2 ? a1 : a0)];
                if(e == 0 || e == 2) { uv[v][0] = src[0]; uv[v][1] = e == 0 ? rim_v : 1.0f - rim_v; }
                else { uv[v][0] = e == 1 ? 1.0f - rim_u : rim_u; uv[v][1] = src[1]; }
            }
            /* outward normal and texture axes of this strip */
            float ud[3], n[3], vd[3];
            float el = 0.0f, nl = 0.0f;
            for(int ax = 0; ax < 3; ax++) { ud[ax] = fr[a1][ax] - fr[a0][ax]; el += ud[ax] * ud[ax]; }
            el = 1.0f / sqrtf(el);
            for(int ax = 0; ax < 3; ax++) {
                ud[ax] *= el;
                /* away from the plaque's centre, within the strip's plane */
                n[ax] = 0.5f * (fr[a0][ax] + fr[a1][ax]) - 0.5f * (fr[0][ax] + fr[2][ax]);
            }
            float along = n[0] * ud[0] + n[1] * ud[1] + n[2] * ud[2];
            for(int ax = 0; ax < 3; ax++) { n[ax] -= along * ud[ax]; nl += n[ax] * n[ax]; }
            nl = 1.0f / sqrtf(nl);
            for(int ax = 0; ax < 3; ax++) n[ax] *= nl;
            vd[0] = n[1] * ud[2] - n[2] * ud[1];
            vd[1] = n[2] * ud[0] - n[0] * ud[2];
            vd[2] = n[0] * ud[1] - n[1] * ud[0];
            bumped_poly(w, (const float (*)[2])uv, 4, n, ud, vd, pass, 1.15f);
        }
    }
}

/* A world-space line as a screen-space quad `hw` pixels either side, cut by
   the scan plane and the near plane. The polygon header must be sent. */
static void draw_segment(const float *wa, const float *wb, uint32_t col, float hw) {
    float a[3] = { wa[0], wa[1], wa[2] }, b[3] = { wb[0], wb[1], wb[2] };
    if(a[1] > clip_y && b[1] > clip_y)
        return;
    for(int k = 0; k < 2; k++) {                       /* scan plane */
        float *p = k ? b : a, *q = k ? a : b;
        if(p[1] > clip_y) {
            float t = (clip_y - p[1]) / (q[1] - p[1]);
            p[0] += (q[0] - p[0]) * t; p[2] += (q[2] - p[2]) * t; p[1] = clip_y;
        }
    }
    float p[2][3];
    for(int k = 0; k < 2; k++) {
        float x = k ? b[0] : a[0], y = k ? b[1] : a[1], z = k ? b[2] : a[2];
        mat_trans_single3_nodiv(x, y, z);
        p[k][0] = x; p[k][1] = y; p[k][2] = z;
    }
    if(p[0][2] < NEAR_Z && p[1][2] < NEAR_Z)
        return;
    for(int k = 0; k < 2; k++) {                       /* near plane */
        if(p[k][2] < NEAR_Z) {
            float *u = p[k], *v = p[1 - k];
            float t = (NEAR_Z - u[2]) / (v[2] - u[2]);
            u[0] += (v[0] - u[0]) * t; u[1] += (v[1] - u[1]) * t; u[2] = NEAR_Z;
        }
    }
    float sx[2], sy[2], iz[2];
    for(int k = 0; k < 2; k++) {
        iz[k] = 1.0f / p[k][2];
        sx[k] = SCREEN_W * 0.5f + focal * p[k][0] * iz[k];
        sy[k] = SCREEN_H * 0.5f - focal * p[k][1] * iz[k];
    }
    float dx = sx[1] - sx[0], dy = sy[1] - sy[0];
    float len = sqrtf(dx * dx + dy * dy);
    if(len < 0.25f)
        return;
    float nx = -dy / len * hw, ny = dx / len * hw;
    emit(sx[0] - nx, sy[0] - ny, iz[0], 0, 0, col, PVR_CMD_VERTEX);
    emit(sx[0] + nx, sy[0] + ny, iz[0], 0, 0, col, PVR_CMD_VERTEX);
    emit(sx[1] - nx, sy[1] - ny, iz[1], 0, 0, col, PVR_CMD_VERTEX);
    emit(sx[1] + nx, sy[1] + ny, iz[1], 0, 0, col, PVR_CMD_VERTEX_EOL);
}

/* The glowing scan plane: a faint cyan sheet (in a grid, for emulators that
   sort per triangle) with a bright rim, sorted against the splats per pixel
   so its bright line traces the object's real outline. */
#define SCAN_GRID 6
#define EDGE_SEGS 8
static void draw_scan_plane(void) {
    int cased = has_case && show_case;
    const float *lo3 = cased ? plinth_lo : scene_lo, *hi3 = cased ? plinth_hi : scene_hi;
    float mx = 0.08f * (hi3[0] - lo3[0]), mz = 0.08f * (hi3[2] - lo3[2]);
    float x0 = lo3[0] - mx, x1 = hi3[0] + mx, z0 = lo3[2] - mz, z1 = hi3[2] + mz, y = clip_y;
    pvr_prim(&case_tr_hdr, sizeof(case_tr_hdr));
    const uint32_t sheet = 0x2c60e0ff;
    for(int i = 0; i < SCAN_GRID; i++) {
        for(int j = 0; j < SCAN_GRID; j++) {
            float xa = x0 + (x1 - x0) * i / SCAN_GRID, xb = x0 + (x1 - x0) * (i + 1) / SCAN_GRID;
            float za = z0 + (z1 - z0) * j / SCAN_GRID, zb = z0 + (z1 - z0) * (j + 1) / SCAN_GRID;
            const float w[4][3] = { {xa, y, za}, {xb, y, za}, {xb, y, zb}, {xa, y, zb} };
            const uint32_t c4[4] = { sheet, sheet, sheet, sheet };
            draw_poly(w, c4, 4);
        }
    }
    const float r[4][3] = { {x0, y, z0}, {x1, y, z0}, {x1, y, z1}, {x0, y, z1} };
    for(int e = 0; e < 4; e++)
        for(int sgi = 0; sgi < EDGE_SEGS; sgi++) {
            const float *a = r[e], *b = r[(e + 1) & 3];
            float pa[3], pb[3];
            for(int ax = 0; ax < 3; ax++) {
                pa[ax] = a[ax] + (b[ax] - a[ax]) * (float)sgi / EDGE_SEGS;
                pb[ax] = a[ax] + (b[ax] - a[ax]) * (float)(sgi + 1) / EDGE_SEGS;
            }
            draw_segment(pa, pb, 0xd090f8ff, 1.2f);
        }
}

/* Glass: each pane is split into a 4x4 grid and each edge into 8 pieces.
   Real hardware sorts translucency per pixel; emulators that sort per
   triangle (Flycast on OpenGL) need the smaller pieces to get it right. */
#define GLASS_GRID 4

static void glass_vertex_colour(const float *p, float alpha, int lit, uint32_t *out) {
    float level = 1.0f, a = alpha;
    if(lit) {
        float l[3];
        float at = light_at(p, l);
        level = 0.35f + 1.2f * at;                     /* follow the scene's light level */
        a += 0.25f * at * at * at;                     /* glint where the lamp comes close */
    }
    *out = pack_rgb(0.72f * level, 0.82f * level, 0.92f * level, (uint32_t)(fminf(a, 1.0f) * 255.0f));
}

/* Glass panes: faint face-on, stronger at grazing angles (a cheap Fresnel
   term). They go in the translucent list, so the PowerVR sorts them against
   the splats. */
/* which: 0 = everything (autosort), 1 = panes facing away from the camera,
   2 = panes facing it, plus the edges (presort: back before the splats,
   front after). */
static void draw_glass(int which) {
    float c[8][3];
    box_corners(case_lo, case_hi, c);
    const int lit = light_is_moving();
    pvr_prim(&case_tr_hdr, sizeof(case_tr_hdr));
    for(int f = 0; f < 5; f++) {                       /* no bottom: it rests on the plinth */
        const float *n = box_normals[f];
        const float *p0 = c[box_faces[f][0]], *p1 = c[box_faces[f][1]], *p3 = c[box_faces[f][3]];
        float cx = 0, cy = 0, cz = 0;
        for(int v = 0; v < 4; v++) {
            cx += c[box_faces[f][v]][0]; cy += c[box_faces[f][v]][1]; cz += c[box_faces[f][v]][2];
        }
        float vx = cam_eye[0] - cx * 0.25f, vy = cam_eye[1] - cy * 0.25f, vz = cam_eye[2] - cz * 0.25f;
        float facing = n[0] * vx + n[1] * vy + n[2] * vz;
        if((which == 1 && facing > 0.0f) || (which == 2 && facing <= 0.0f))
            continue;
        float cosv = fabsf(facing) / sqrtf(vx * vx + vy * vy + vz * vz);
        float fres = 1.0f - cosv;
        float alpha = 0.035f + 0.20f * fres * fres * fres;

        /* grid points: p0 + s*(p1-p0) + t*(p3-p0) */
        float g[GLASS_GRID + 1][GLASS_GRID + 1][3];
        uint32_t gc[GLASS_GRID + 1][GLASS_GRID + 1];
        for(int i = 0; i <= GLASS_GRID; i++) {
            for(int j = 0; j <= GLASS_GRID; j++) {
                float su = (float)i / GLASS_GRID, tv = (float)j / GLASS_GRID;
                for(int a = 0; a < 3; a++)
                    g[i][j][a] = p0[a] + su * (p1[a] - p0[a]) + tv * (p3[a] - p0[a]);
                float top = (g[i][j][1] - case_lo[1]) / (case_hi[1] - case_lo[1]);
                glass_vertex_colour(g[i][j], alpha + 0.03f * top, lit, &gc[i][j]);
            }
        }
        for(int i = 0; i < GLASS_GRID; i++) {
            for(int j = 0; j < GLASS_GRID; j++) {
                const float w[4][3] = {
                    { g[i][j][0], g[i][j][1], g[i][j][2] },
                    { g[i + 1][j][0], g[i + 1][j][1], g[i + 1][j][2] },
                    { g[i + 1][j + 1][0], g[i + 1][j + 1][1], g[i + 1][j + 1][2] },
                    { g[i][j + 1][0], g[i][j + 1][1], g[i][j + 1][2] },
                };
                const uint32_t col[4] = { gc[i][j], gc[i + 1][j], gc[i + 1][j + 1], gc[i][j + 1] };
                draw_poly(w, col, 4);
            }
        }
    }

    /* Metal edges: the 12 box edges as thin screen-space quads, in pieces.
       Presort: an edge farther from the camera than the case's centre goes
       with the back panes, before the splats, so the object hides it. */
    static const int edges[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}
    };
    const float level = lit ? 0.45f : 1.0f;
    const uint32_t ec = pack_rgb(0.78f * level, 0.86f * level, 0.94f * level, 0x70);
    float ctr[3], dc = 0.0f;
    for(int ax = 0; ax < 3; ax++) {
        ctr[ax] = 0.5f * (case_lo[ax] + case_hi[ax]);
        dc += (cam_eye[ax] - ctr[ax]) * (cam_eye[ax] - ctr[ax]);
    }
    for(int e = 0; e < 12; e++) {
        const float *ea = c[edges[e][0]], *eb = c[edges[e][1]];
        if(which) {
            float de = 0.0f;
            for(int ax = 0; ax < 3; ax++) {
                float m = 0.5f * (ea[ax] + eb[ax]) - cam_eye[ax];
                de += m * m;
            }
            if((de > dc) != (which == 1))
                continue;
        }
        for(int sgi = 0; sgi < EDGE_SEGS; sgi++) {
            float pa[3], pb[3];
            for(int ax = 0; ax < 3; ax++) {
                pa[ax] = ea[ax] + (eb[ax] - ea[ax]) * (float)sgi / EDGE_SEGS;
                pb[ax] = ea[ax] + (eb[ax] - ea[ax]) * (float)(sgi + 1) / EDGE_SEGS;
            }
            draw_segment(pa, pb, ec, 0.7f);
        }
    }
}

/* Presort: counting sort on depth (1/z quantised over this frame's own range,
   far first), then stream the sprites to the Tile Accelerator in that order. */
/* light_iz: the light marker's depth, to draw it in its place among the
   splats (so the model hides it when it passes behind); 0 for none. */
static void emit_presorted(int n, float izmin, float izmax, uint32_t h0, uint32_t h1,
                           uint32_t h2, uint32_t h3, float light_iz) {
    static uint32_t count[SORT_BUCKETS];
    if(n <= 0) {
        if(light_iz > 0.0f)
            draw_light_marker();
        return;
    }
    float scale = (SORT_BUCKETS - 1) / (izmax - izmin + 1e-9f);
    memset(count, 0, sizeof(count));
    for(int i = 0; i < n; i++) {
        int k = (int)((sort_recs[i].iz - izmin) * scale);
        sort_keys[i] = (uint16_t)k;
        count[k]++;
    }
    uint32_t sum = 0;
    for(int b = 0; b < SORT_BUCKETS; b++) {
        uint32_t c = count[b];
        count[b] = sum;
        sum += c;
    }
    for(int i = 0; i < n; i++)
        sort_order[count[sort_keys[i]]++] = (uint16_t)i;

    for(int o = 0; o < n; o++) {
        const sorted_splat_t *r = &sort_recs[sort_order[o]];
        if(light_iz > 0.0f && r->iz > light_iz) {   /* the first splat nearer than the light */
            draw_light_marker();
            light_iz = 0.0f;
        }
        uint32_t *h = (uint32_t *)DR_TARGET();
        h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3;
        h[4] = r->col; h[5] = r->spec; h[6] = 0; h[7] = 0;
        DR_COMMIT(h);
        union { float f; uint32_t u; } *q = DR_TARGET();
        q[0].u = PVR_CMD_VERTEX_EOL;
        q[1].f = r->sx - r->ax - r->bx; q[2].f = r->sy - r->ay - r->by; q[3].f = r->iz;
        q[4].f = r->sx + r->ax - r->bx; q[5].f = r->sy + r->ay - r->by; q[6].f = r->iz;
        q[7].f = r->sx + r->ax + r->bx;
        DR_COMMIT(q);
        q = DR_TARGET();
        q[0].f = r->sy + r->ay + r->by; q[1].f = r->iz;
        q[2].f = r->sx - r->ax + r->bx; q[3].f = r->sy - r->ay + r->by;
        q[4].u = 0; q[5].u = spr_auv; q[6].u = spr_buv; q[7].u = spr_cuv;
        DR_COMMIT(q);
    }
    if(light_iz > 0.0f)
        draw_light_marker();                    /* nearer than every splat */
}

/* Diffuse lighting depends only on the light, not on the camera, and the light
   moves slowly. So each splat's lit colour is cached and only every
   LIGHT_STRIDE-th splat (rotating) is recomputed per frame: a quarter of the
   cost, and no splat is more than 4 frames (67 ms) out of date. A scene or
   mode change recomputes everything in one go. */
#define LIGHT_STRIDE 4

static void update_lighting(void) {
    if(light_mode != LIGHT_DIFFUSE && light_mode != LIGHT_DIFFUSE_FOG) {
        lit_valid = 0;
        return;
    }
    int start = lit_phase, step = LIGHT_STRIDE;
    if(!lit_valid) {
        start = 0;
        step = 1;
        lit_valid = 1;
    }
    lit_phase = (lit_phase + 1) % LIGHT_STRIDE;

    const float lpx = light_pos[0], lpy = light_pos[1], lpz = light_pos[2];
    const float lr2 = light_range2;
    const float gain = LIGHT_GAIN * 256.0f;
    for(int i = start; i < splat_total; i += step) {
        const splat_t *s = &splats[i];
        /* n is the splat's shortest axis scaled by flatness f, so round splats
           (f = 0) take the light evenly and flat ones by their facing.
           Two-sided, since splat normals have no sign. */
        float lx = lpx - s->px, ly = lpy - s->py, lz = lpz - s->pz;
        float d2 = lx * lx + ly * ly + lz * lz + 1e-4f;
        float ia = frsqrt(lr2 + d2);
        float atten = lr2 * ia * ia;                 /* r^2 / (r^2 + d^2) */
        float nx = s->m[0][3], ny = s->m[1][3], nz = s->m[2][3];
        float f2 = nx * nx + ny * ny + nz * nz;
        float f = f2 * frsqrt(f2 + 1e-12f);
        float ndl = fabsf(nx * lx + ny * ly + nz * lz) * frsqrt(d2);
        int kl = (int)((1.0f - f + ndl) * atten * gain);
        uint32_t col = s->argb;
        uint32_t kr = LIGHT_AMBIENT + kl;
        uint32_t kg = LIGHT_AMBIENT + (kl * 225 >> 8);  /* warm light */
        uint32_t kb = LIGHT_AMBIENT + (kl * 170 >> 8);
        uint32_t r = ((col >> 16) & 255) * kr >> 8;
        uint32_t g = ((col >> 8) & 255) * kg >> 8;
        uint32_t b = (col & 255) * kb >> 8;
        if(r > 255) r = 255;
        if(g > 255) g = 255;
        if(b > 255) b = 255;
        lit_cols[i] = (col & 0xff000000) | (r << 16) | (g << 8) | b;
    }
}

static void render_splats(void) {
    update_lighting();
    /* Each light mode is compiled four times: with and without the scan-line
       test, and for autosort and presort, so each frame runs a loop with
       only the work it needs. */
    const int scan = trans_state != TRANS_NONE, pre = sort_mode;
#define RENDER_VARIANTS(m) \
    do { \
        if(scan) { if(pre) render_splats_mode(m, 1, 1); else render_splats_mode(m, 1, 0); } \
        else     { if(pre) render_splats_mode(m, 0, 1); else render_splats_mode(m, 0, 0); } \
    } while(0)
    switch(light_mode) {
        case LIGHT_FOG:         RENDER_VARIANTS(LIGHT_FOG); break;
        case LIGHT_GLOW:        RENDER_VARIANTS(LIGHT_GLOW); break;
        case LIGHT_DIFFUSE:     RENDER_VARIANTS(LIGHT_DIFFUSE); break;
        case LIGHT_DIFFUSE_FOG: RENDER_VARIANTS(LIGHT_DIFFUSE_FOG); break;
        default:                RENDER_VARIANTS(LIGHT_OFF); break;
    }
#undef RENDER_VARIANTS
}

/* ------------------------------------------------------------------------ */
/* Logo: three translucent ellipses (they re-sort as their depths swap) and */
/* the "dcsplat" wordmark. Title screen and corner watermark.               */
/* ------------------------------------------------------------------------ */

/* A textured screen-space sprite: centre, half-axes a and b, colour. */
static void emit_sprite(const pvr_sprite_hdr_t *hdr, float cx, float cy, float z,
                        float ax, float ay, float bx, float by, uint32_t col) {
    const float r = res_scale;              /* laid out at 640x480 */
    cx *= r; cy *= r; ax *= r; ay *= r; bx *= r; by *= r;
    const uint32_t *hs = (const uint32_t *)hdr;
    uint32_t *h = (uint32_t *)DR_TARGET();
    h[0] = hs[0]; h[1] = hs[1]; h[2] = hs[2]; h[3] = hs[3];
    h[4] = col; h[5] = 0; h[6] = 0; h[7] = 0;
    DR_COMMIT(h);
    union { float f; uint32_t u; } *q = DR_TARGET();
    q[0].u = PVR_CMD_VERTEX_EOL;
    q[1].f = cx - ax - bx; q[2].f = cy - ay - by; q[3].f = z;
    q[4].f = cx + ax - bx; q[5].f = cy + ay - by; q[6].f = z;
    q[7].f = cx + ax + bx;
    DR_COMMIT(q);
    q = DR_TARGET();
    q[0].f = cy + ay + by; q[1].f = z;
    q[2].f = cx - ax + bx; q[3].f = cy - ay + by;
    q[4].u = 0; q[5].u = 0x00000000; q[6].u = 0x3f800000; q[7].u = 0x3f803f80;
    DR_COMMIT(q);
}

/* The mark, in a `size`-pixel box centred on (cx, cy). The ellipses' depths
   oscillate out of phase, so the PowerVR re-sorts their overlaps live. */
static void draw_logo_mark(float cx, float cy, float size, float t, float alpha) {
    static const float e[3][6] = {        /* centre x, y, rx, ry (120 box), angle (deg), phase */
        { 48, 62, 34, 18, -35, 0.0f }, { 70, 56, 34, 18, 35, 2.1f }, { 60, 76, 38, 14, 0, 4.2f } };
    static const uint32_t rgb[3] = { 0xff4d6d, 0x2ec4f1, 0xffc83d };
    const float k = size / 120.0f;
    uint32_t a = (uint32_t)(alpha * 0.75f * 255.0f);
    for(int i = 0; i < 3; i++) {
        float th = e[i][4] * (F_PI / 180.0f) + 0.06f * sinf(t * 0.7f + e[i][5]);
        float c = cosf(th), sn = sinf(th);
        float x = cx + (e[i][0] - 60.0f + 2.0f * sinf(t * 0.5f + e[i][5])) * k;
        float y = cy + (e[i][1] - 60.0f + 2.0f * cosf(t * 0.6f + e[i][5])) * k;
        float rx = e[i][2] * k, ry = e[i][3] * k;
        float z = 50.0f + 10.0f * sinf(t * 0.9f + e[i][5]);    /* in front of any splat */
        emit_sprite(&hdr_disc, x, y, z, rx * c, rx * sn, -ry * sn, ry * c, (a << 24) | rgb[i]);
    }
}

static void draw_wordmark(float cx, float cy, float width, float alpha) {
    uint32_t a = (uint32_t)(alpha * 255.0f);
    emit_sprite(&hdr_word, cx, cy, 60.0f, width * 0.5f, 0.0f, 0.0f, width * 0.125f,
                (a << 24) | 0xffffff);
}

static void draw_watermark(float t) {
    draw_logo_mark(530.0f, 446.0f, 34.0f, t, 0.75f);
    draw_wordmark(590.0f, 446.0f, 92.0f, 0.70f);
}

static void hud_text(float x, float y, const char *str, uint32_t col);

static void hud_text_centred(float y, const char *str, uint32_t col) {
    hud_text(VIRT_W * 0.5f - (strlen(str) * HUD_ADVANCE - HUD_P) * 0.5f, y, str, col);
}

/* The loading screen, while a scene streams in from the SD card: the scan
   plane's violet beam, drawn as a row of Gaussian splats that light up from
   left to right as the file arrives, with a bright head at the read point
   and motes rising off the lit part. */
static void render_loading(float p, float t) {
    const float x0 = 140.0f, x1 = 500.0f, y = 228.0f, head = x0 + (x1 - x0) * p;
    char line[48];
    frame_wait();
    pvr_scene_begin();
    pvr_list_begin(PVR_LIST_OP_POLY);
    pvr_prim(&hud_hdr, sizeof(hud_hdr));
    hud_text_centred(256, load_title, 0xfff0f4f8);
    snprintf(line, sizeof(line), "%s  %d%%", sd_mounted ? "READING SD CARD" : "LOADING", (int)(p * 100.0f));
    hud_text_centred(278, line, 0xffb8a8f0);
    pvr_list_finish();
    if(PT_LIST_ON) { pvr_list_begin(PVR_LIST_PT_POLY); pvr_list_finish(); }
    pvr_list_begin(PVR_LIST_TR_POLY);
    const int N = 48;
    for(int i = 0; i < N; i++) {                 /* the beam, unlit then lit */
        float u = (i + 0.5f) / N, x = x0 + (x1 - x0) * u;
        uint32_t col;
        if(u > p)
            col = 0x302c60e0;
        else {
            float a = 0.55f + 0.25f * sinf(t * 6.0f - i * 0.45f);
            col = ((uint32_t)(a * 255.0f) << 24) | 0xd090f8;
        }
        emit_sprite(&hdr_plain, x, y, 90.0f, 9.0f, 0.0f, 0.0f, 4.0f, col);
    }
    for(int k = 0; k < 24 && p > 0.02f; k++) {   /* motes rising off it */
        float h1 = fabsf(fmodf(sinf(k * 12.9898f) * 43758.55f, 1.0f));   /* scattered */
        float h2 = fabsf(fmodf(sinf(k * 78.233f) * 12345.67f, 1.0f));
        float ph = fmodf(t * (0.5f + 0.4f * h2) + h1 * 3.0f, 1.0f);
        float x = x0 + h1 * (head - x0);
        float a = (1.0f - ph) * 0.6f;
        emit_sprite(&hdr_plain, x, y - 6.0f - ph * 54.0f, 92.0f, 2.5f, 0.0f, 0.0f, 2.5f,
                    ((uint32_t)(a * 255.0f) << 24) | 0xe8d8ff);
    }
    emit_sprite(&hdr_plain, head, y, 94.0f, 30.0f, 0.0f, 0.0f, 11.0f, 0xa0b080ff);   /* head */
    emit_sprite(&hdr_plain, head, y, 96.0f, 10.0f, 0.0f, 0.0f, 4.0f, 0xf0ffffff);
    pvr_list_finish();
    pvr_scene_finish();
}

#ifdef DCSPLAT_DIAG
#define TITLE_SECONDS 60.0f                /* time to read the diagnostics */
#else
#define TITLE_SECONDS 10.0f
#endif
static const char *const title_url = "GITHUB.COM/MAVERICKUK/DCSPLAT";

/* One title-screen frame. */
static void render_title(float t) {
    float fade = t < 1.0f ? t : 1.0f;
    pvr_list_begin(PVR_LIST_OP_POLY);
    pvr_prim(&hud_hdr, sizeof(hud_hdr));
#ifdef DCSPLAT_DIAG
    {
        static int frames;
        char line[64];
        for(int i = 0; i < diag_n; i++)
            hud_text(8, 8 + i * 16, diag_log[i], 0xff80ff80);
        snprintf(line, sizeof(line), "FRAME %d  T %.1f  LAST %s", ++frames, (double)t, diag_stage);
        hud_text(8, 8 + DIAG_LINES * 16 + 4, line, 0xffffff60);
    }
#endif
    if(t > 0.6f) {
        hud_text_centred(326, "GAUSSIAN SPLATTING ON THE DREAMCAST", 0xffc0cad6);
        hud_text_centred(352, "A CAMERA  B HUD  X GLASS  Y LIGHT  START SIZE", 0xfff0f4f8);
        hud_text_centred(370, "DPAD SCENES AND DETAIL  STICK AND TRIGGERS MOVE", 0xfff0f4f8);
        hud_text_centred(388, "HOLD  A RES  B MUSIC  X EXTENT  Y CODEC  START SORT", 0xfff0f4f8);
        hud_text_centred(416, title_url, 0xffffc83d);
        if(((int)(t * 2.0f)) & 1)
            hud_text_centred(446, "PRESS START    Y FOR BENCHMARK", 0xffffffff);
        if(warn_text[0])
            hud_text_centred(300, warn_text, 0xffff6060);
    }
    pvr_list_finish();
    if(PT_LIST_ON) pvr_list_begin(PVR_LIST_PT_POLY);
    if(PT_LIST_ON) pvr_list_finish();
    pvr_list_begin(PVR_LIST_TR_POLY);
#ifndef DCSPLAT_NO_TITLE_TR                 /* hardware test: no sprites on the title */
    draw_logo_mark(VIRT_W * 0.5f, 140.0f, 190.0f, t, fade);
    draw_wordmark(VIRT_W * 0.5f, 268.0f, 380.0f, fade);
#endif
    pvr_list_finish();
}

/* ------------------------------------------------------------------------ */
/* HUD text: a 5x7 pixel font drawn as opaque quads (no BIOS font needed)    */
/* ------------------------------------------------------------------------ */

/* Each row is 5 bits, the leftmost pixel in bit 4. Lower case is drawn as
   upper case. */
static const struct { char ch; uint8_t rows[7]; } glyph_src[] = {
    {'0', {0x0e,0x11,0x13,0x15,0x19,0x11,0x0e}}, {'1', {0x04,0x0c,0x04,0x04,0x04,0x04,0x0e}}, {'2', {0x0e,0x11,0x01,0x02,0x04,0x08,0x1f}},
    {'3', {0x1f,0x02,0x04,0x02,0x01,0x11,0x0e}}, {'4', {0x02,0x06,0x0a,0x12,0x1f,0x02,0x02}}, {'5', {0x1f,0x10,0x1e,0x01,0x01,0x11,0x0e}},
    {'6', {0x06,0x08,0x10,0x1e,0x11,0x11,0x0e}}, {'7', {0x1f,0x01,0x02,0x04,0x08,0x08,0x08}}, {'8', {0x0e,0x11,0x11,0x0e,0x11,0x11,0x0e}},
    {'9', {0x0e,0x11,0x11,0x0f,0x01,0x02,0x0c}}, {'A', {0x0e,0x11,0x11,0x1f,0x11,0x11,0x11}}, {'B', {0x1e,0x11,0x11,0x1e,0x11,0x11,0x1e}},
    {'C', {0x0e,0x11,0x10,0x10,0x10,0x11,0x0e}}, {'D', {0x1c,0x12,0x11,0x11,0x11,0x12,0x1c}}, {'E', {0x1f,0x10,0x10,0x1e,0x10,0x10,0x1f}},
    {'F', {0x1f,0x10,0x10,0x1e,0x10,0x10,0x10}}, {'G', {0x0e,0x11,0x10,0x17,0x11,0x11,0x0f}}, {'H', {0x11,0x11,0x11,0x1f,0x11,0x11,0x11}},
    {'I', {0x0e,0x04,0x04,0x04,0x04,0x04,0x0e}}, {'J', {0x07,0x02,0x02,0x02,0x02,0x12,0x0c}}, {'K', {0x11,0x12,0x14,0x18,0x14,0x12,0x11}},
    {'L', {0x10,0x10,0x10,0x10,0x10,0x10,0x1f}}, {'M', {0x11,0x1b,0x15,0x15,0x11,0x11,0x11}}, {'N', {0x11,0x11,0x19,0x15,0x13,0x11,0x11}},
    {'O', {0x0e,0x11,0x11,0x11,0x11,0x11,0x0e}}, {'P', {0x1e,0x11,0x11,0x1e,0x10,0x10,0x10}}, {'Q', {0x0e,0x11,0x11,0x11,0x15,0x12,0x0d}},
    {'R', {0x1e,0x11,0x11,0x1e,0x14,0x12,0x11}}, {'S', {0x0f,0x10,0x10,0x0e,0x01,0x01,0x1e}}, {'T', {0x1f,0x04,0x04,0x04,0x04,0x04,0x04}},
    {'U', {0x11,0x11,0x11,0x11,0x11,0x11,0x0e}}, {'V', {0x11,0x11,0x11,0x11,0x11,0x0a,0x04}}, {'W', {0x11,0x11,0x11,0x15,0x15,0x15,0x0a}},
    {'X', {0x11,0x11,0x0a,0x04,0x0a,0x11,0x11}}, {'Y', {0x11,0x11,0x11,0x0a,0x04,0x04,0x04}}, {'Z', {0x1f,0x01,0x02,0x04,0x08,0x10,0x1f}},
    {'.', {0x00,0x00,0x00,0x00,0x00,0x0c,0x0c}}, {'/', {0x00,0x01,0x02,0x04,0x08,0x10,0x00}}, {':', {0x00,0x0c,0x0c,0x00,0x0c,0x0c,0x00}},
    {'-', {0x00,0x00,0x00,0x1f,0x00,0x00,0x00}}, {',', {0x00,0x00,0x00,0x00,0x0c,0x04,0x08}}, {'+', {0x00,0x04,0x04,0x1f,0x04,0x04,0x00}},
    {'%', {0x18,0x19,0x02,0x04,0x08,0x13,0x03}}, {'(', {0x02,0x04,0x08,0x08,0x08,0x04,0x02}}, {')', {0x08,0x04,0x02,0x02,0x02,0x04,0x08}},
    {'?', {0x0e,0x11,0x01,0x02,0x04,0x00,0x04}}, {'!', {0x04,0x04,0x04,0x04,0x04,0x00,0x04}}, {'=', {0x00,0x00,0x1f,0x00,0x1f,0x00,0x00}},
    {'\'', {0x0c,0x04,0x08,0x00,0x00,0x00,0x00}}, {'<', {0x02,0x04,0x08,0x10,0x08,0x04,0x02}}, {'>', {0x08,0x04,0x02,0x01,0x02,0x04,0x08}},
    {'_', {0x00,0x00,0x00,0x00,0x00,0x00,0x1f}}, {'*', {0x00,0x04,0x15,0x0e,0x15,0x04,0x00}}, {'#', {0x0a,0x0a,0x1f,0x0a,0x1f,0x0a,0x0a}},
    {'~', {0x00,0x00,0x08,0x15,0x02,0x00,0x00}}, {'\\', {0x00,0x10,0x08,0x04,0x02,0x01,0x00}},
};

static const uint8_t *glyph_rows(char ch) {
    if(ch >= 'a' && ch <= 'z')
        ch -= 'a' - 'A';
    for(size_t g = 0; g < sizeof(glyph_src) / sizeof(glyph_src[0]); g++)
        if(glyph_src[g].ch == ch)
            return glyph_src[g].rows;
    return NULL;
}

static void hud_quad(float x, float y, float w, float h, uint32_t col) {
    x *= res_scale; y *= res_scale; w *= res_scale; h *= res_scale;   /* laid out at 640x480 */
    const float z = 100.0f;                    /* in front of everything */
    emit(x, y, z, 0, 0, col, PVR_CMD_VERTEX);
    emit(x + w, y, z, 0, 0, col, PVR_CMD_VERTEX);
    emit(x, y + h, z, 0, 0, col, PVR_CMD_VERTEX);
    emit(x + w, y + h, z, 0, 0, col, PVR_CMD_VERTEX_EOL);
}

static void hud_text(float x, float y, const char *str, uint32_t col) {
    const float p = HUD_P;                     /* one font pixel, in the 640x480 layout */
    if(lowres) {                               /* start on a whole screen pixel */
        x = 2.0f * floorf(x * 0.5f);
        y = 2.0f * floorf(y * 0.5f);
    }
    const float sh = lowres ? 2.0f : 1.0f;     /* shadow offset: one screen pixel */
    for(; *str; str++, x += HUD_ADVANCE) {
        const uint8_t *rows = glyph_rows(*str);
        if(!rows)
            continue;
        /* One quad per horizontal run of pixels (and one for its shadow) */
        for(int r = 0; r < 7; r++) {
            for(int c = 0; c < 5; ) {
                if(!(rows[r] & (0x10 >> c))) { c++; continue; }
                int e = c;
                while(e < 5 && (rows[r] & (0x10 >> e)))
                    e++;
                float qx = x + c * p, qy = y + r * p, w = (e - c) * p;
                hud_quad(qx + sh, qy + sh, w, p, 0xff000000);
                hud_quad(qx, qy, w, p, col);
                c = e;
            }
        }
    }
}

static void detail_update(const pvr_stats_t *st) {
    const int fps = detail_fps[detail_level];
    if(fps <= 0) {
        detail_cap = MAX_SPLATS;
        return;
    }
#ifdef DCSPLAT_FAKE_FILL                    /* emulator test: the console's measured cost */
    float ms = 13.0f + 0.013f * (float)last_drawn;
#else
    static uint64_t seen;
    if(st->rnd_last_time == seen)
        return;                             /* no new render measured yet */
    seen = st->rnd_last_time;
    float ms = (float)st->rnd_last_time / 1e6f;
#endif
    if(ms <= 0.0f || ms > 5000.0f)
        return;
    float target = 900.0f / (float)fps;     /* 10% headroom */
    /* Not while a scene scans in or out: only part of it is drawn, and the
       cap would collapse to that part and take seconds to climb back. And
       grow from the cap, not from what was drawn: splats culled off screen
       would otherwise ratchet the cap down while the frame is cheap. */
    if(trans_state != TRANS_NONE)
        return;
    int basis = detail_cap;
    if(ms > target) {
        float f = target / ms;
        if(f < 0.7f) f = 0.7f;              /* settle over a few frames */
        detail_cap = (int)((float)basis * f);
    }
    else if(ms < 0.8f * target) {
        detail_cap = basis + basis / 20 + 50;
    }
    if(detail_cap < 500) detail_cap = 500;
    if(detail_cap > MAX_SPLATS) detail_cap = MAX_SPLATS;
}

static void render_hud(const pvr_stats_t *st) {
    if(show_hud) {
        char line[64];
        pvr_prim(&hud_hdr, sizeof(hud_hdr));
        snprintf(line, sizeof(line), "FPS %.1f", (double)st->frame_rate);
        hud_text(16, 16, line, 0xffffe070);
        if(detail_fps[detail_level] > 0)
            snprintf(line, sizeof(line), "SPLATS %d/%d  AUTO %d FPS", last_drawn, draw_count,
                     detail_fps[detail_level]);
        else
            snprintf(line, sizeof(line), "SPLATS %d/%d  ALL", last_drawn, draw_count);
        hud_text(16, 34, line, 0xffffffff);
        snprintf(line, sizeof(line), "CPU %.1f MS", (double)cpu_ms);
        hud_text(16, 52, line, 0xffffffff);
        /* PVR render time: meaningful on real hardware, not in emulators. */
        snprintf(line, sizeof(line), "GPU %.1f MS", (double)(st->rnd_last_time / 1000) / 1000.0);
        hud_text(16, 70, line, 0xffffffff);
        snprintf(line, sizeof(line), "OPB %dK", (int)(st->opb_overflow_used / 1024));
        hud_text(16, 88, line, 0xffffffff);
        snprintf(line, sizeof(line), "LIGHT %s", light_names[light_mode]);
        hud_text(16, 106, line, 0xff80c0ff);
        snprintf(line, sizeof(line), "CAMERA %s", director_on ? director_shot_name() : "MANUAL");
        hud_text(16, 124, line, 0xff80c0ff);
        hud_text(16, 142, sort_mode ? "SORT CPU PRESORT" : "SORT PVR AUTOSORT", 0xff80c0ff);
        snprintf(line, sizeof(line), "EXTENT %.1f SIGMA  MUSIC %c  %s", (double)sigma_k,
                 music_variant ? 'B' : 'A', lowres ? "320X240" : "640X480");
        hud_text(16, 160, line, 0xff80c0ff);
        if(size_mode) {
            snprintf(line, sizeof(line), "SIZE X%.2f", (double)size_mul[size_mode]);
            hud_text(16, 178, line, 0xff80c0ff);
        }
        /* IN: times the HUD was switched (B). ERR: the PVR's error interrupts
           since start-up (ISP, strip, parameter, OPB, TA input, TA overflow). */
        snprintf(line, sizeof(line), "IN %lu  GL %lu  ERR %lu %lu %lu %lu %lu %lu  %s", (unsigned long)hud_toggles,
                 (unsigned long)pad_glitches,
                 (unsigned long)pvr_errs[0], (unsigned long)pvr_errs[1], (unsigned long)pvr_errs[2],
                 (unsigned long)pvr_errs[3], (unsigned long)pvr_errs[4], (unsigned long)pvr_errs[5],
                 scene_source);
        hud_text(16, size_mode ? 196 : 178, line, 0xff80c0ff);
        if(warn_text[0])
            hud_text(16, 214, warn_text, 0xffff6060);
#ifdef DCSPLAT_DIAG
        for(int i = 0; i < diag_n; i++)
            hud_text(330, 16 + i * 16, diag_log[i], 0xff80ff80);
#endif
        snprintf(line, sizeof(line), "%d/%d %s", scene_index + 1, scene_count, scene_title);
        hud_text(16, 430, line, 0xffffe070);
        hud_text(16, 448, "GAUSSIAN SPLATTING ON SH4 + PVR2", 0xff90a0b0);
    }
}

/* ------------------------------------------------------------------------ */
/* Camera director: a loop of shots, each easing elevation, distance and     */
/* target height towards its own goal while orbiting at its own speed.       */
/* ------------------------------------------------------------------------ */

typedef struct {
    const char *name;
    float dur;                            /* seconds */
    float az_speed;                       /* radians per second (negative = reverse) */
    float el;                             /* elevation goal, radians */
    float dist;                           /* distance goal, x the scene's default */
    float ty;                             /* target height offset, x default distance */
} shot_t;

static const shot_t shots[] = {
    { "WIDE ORBIT", 8.0f,  0.22f, 0.35f, 1.15f,  0.00f },
    { "PUSH IN",    7.0f,  0.07f, 0.12f, 0.55f, -0.03f },
    { "CRANE UP",   7.0f,  0.18f, 1.05f, 0.85f,  0.00f },
    { "LOW SWEEP",  7.0f, -0.30f, 0.04f, 0.75f, -0.05f },
    { "PULL BACK",  7.0f,  0.12f, 0.55f, 1.35f,  0.03f },
};
#define SHOT_COUNT (int)(sizeof(shots) / sizeof(shots[0]))

static int shot_idx;
static float shot_time, from_el, from_dist, from_ty, prev_speed;
static float base_el;                     /* elevation before the handheld sway */

static const char *director_shot_name(void) { return shots[shot_idx].name; }

static void director_reset(void) {
    shot_idx = 0;
    shot_time = 0.0f;
    from_el = base_el = cam_el;
    from_dist = cam_dist;
    from_ty = cam_ty;
    prev_speed = shots[0].az_speed;
}

static float smooth(float u) {
    if(u < 0.0f) u = 0.0f;
    if(u > 1.0f) u = 1.0f;
    return u * u * (3.0f - 2.0f * u);
}

/* Returns 1 when the shot list has wrapped (attract mode: next scene). */
static int director_update(float dt, float now) {
    const shot_t *sh = &shots[shot_idx];
    const float d0 = cam_default[2];
    const int interior = d0 < 4.0f;       /* rooms: stay below the ceiling, inside the walls */
    float el = sh->el, dist = sh->dist;
    if(interior) {
        if(el > 0.45f) el = 0.45f;
        if(dist > 1.1f) dist = 1.1f;
    }
    if(has_case && show_case && dist * d0 < case_radius * 1.12f)
        dist = case_radius * 1.12f / d0;              /* stay outside the glass */

    shot_time += dt;
    float e = smooth(shot_time / sh->dur);
    base_el = from_el + (el - from_el) * e;
    cam_dist = from_dist + (dist * d0 - from_dist) * e;
    cam_ty = from_ty + (cam_default[3] + sh->ty * d0 - from_ty) * e;
    /* orbit speed blends in over the first 1.5 s so the turn never jerks */
    cam_az += (prev_speed + (sh->az_speed - prev_speed) * smooth(shot_time / 1.5f)) * dt;
    /* a little handheld sway */
    cam_el = base_el + 0.02f * sinf(now * 0.9f) + 0.01f * sinf(now * 2.3f);

    if(shot_time >= sh->dur) {
        prev_speed = sh->az_speed;
        from_el = base_el;
        from_dist = cam_dist;
        from_ty = cam_ty;
        shot_time = 0.0f;
        shot_idx = (shot_idx + 1) % SHOT_COUNT;
        return shot_idx == 0;
    }
    return 0;
}

/* The light circles the scene on a Lissajous path, bobbing up and down. */
static void light_update(float now) {
    const float d0 = cam_default[2];
    const float R = 0.45f * d0;
    light_pos[0] = R * cosf(now * 0.6f);
    light_pos[1] = cam_default[3] + R * (0.1f + 0.35f * sinf(now * 1.1f));
    light_pos[2] = 0.85f * R * sinf(now * 0.6f);
    float range = 0.6f * d0;
    light_range2 = range * range;
}

/* ------------------------------------------------------------------------ */
/* Ambient music: a 64 s stereo loop of AICA 4-bit ADPCM (tools/make_music.py). */
/* An AICA voice can only loop 65535 samples (~3 s), so it is streamed: the  */
/* AICA plays a small double buffer in sound RAM and the SH-4 refills it    */
/* (~22 KB/s) straight from the romdisk, wrapping at the loop point.        */
/* ------------------------------------------------------------------------ */

#define MUSIC_RATE 22050
#define MUSIC_VOL 150                     /* 0..255 at full fade */
static snd_stream_hnd_t music_stream = SND_STREAM_INVALID;
static const uint8_t *music_data;         /* left channel, then right channel */
static size_t music_half, music_pos;      /* bytes per channel, play position */
static uint32_t music_streamed;           /* bytes fed per channel, for the log */
static int music_on = 1, music_playing, music_sent = -1;
static float music_fade;                  /* 0..1 */
/* The stream plays the title jingle once, then near-silence, then the loop. */
enum { SRC_JINGLE, SRC_SILENCE, SRC_MUSIC };
static int music_src = SRC_MUSIC;
static const uint8_t *jingle_data;
static size_t jingle_half, jingle_pos;
/* A/B: two encodings of the music and jingle, for a decoder without (A) and
   with (B) a x254/256 leak; which matches the real AICA is untested. Hold Y
   to switch. B is only on the disc (RAM allows both there). */
static const uint8_t *music_enc[2], *jingle_enc[2];
#define JINGLE_VOL 190

/* Direct stream callback: copy the next `req` bytes of each channel into the
   AICA-side buffers. */
static size_t music_fill(snd_stream_hnd_t hnd, uintptr_t left, uintptr_t right, size_t req) {
    (void)hnd;
    size_t done = 0;
    /* ADPCM silence: codes 0 and 8 alternating (up a step, down a step)
       settle at about -70 dB; a run of zero codes would drift upwards. */
    static uint8_t quiet[1024] __attribute__((aligned(4)));
    if(!quiet[0])
        memset(quiet, 0x80, sizeof(quiet));
    while(done < req && music_src != SRC_MUSIC) {
        size_t n = req - done;
        if(music_src == SRC_JINGLE) {
            if(n > jingle_half - jingle_pos)
                n = jingle_half - jingle_pos;
            spu_memload(left + done, jingle_data + jingle_pos, n);
            spu_memload(right + done, jingle_data + jingle_half + jingle_pos, n);
            jingle_pos += n;
            if(jingle_pos >= jingle_half)
                music_src = SRC_SILENCE;
        }
        else {
            if(n > sizeof(quiet))
                n = sizeof(quiet);
            spu_memload(left + done, quiet, n);
            spu_memload(right + done, quiet, n);
        }
        done += n;
    }
    while(done < req) {
        size_t n = req - done;
        if(n > music_half - music_pos)
            n = music_half - music_pos;
        spu_memload(left + done, music_data + music_pos, n);
        spu_memload(right + done, music_data + music_half + music_pos, n);
        done += n;
        music_pos += n;
        if(music_pos >= music_half)
            music_pos = 0;                    /* seamless: the loop is periodic */
    }
    music_streamed += req;
    return req;
}

/* Stream data rule: each channel starts 4-byte aligned and is a whole number
   of 32-byte blocks. spu_memload reads the source 4 bytes at a time, and on a
   real SH-4 an unaligned read is an address-error exception (Flycast lets it
   pass). An odd-sized jingle put its right channel on an odd address, which
   crashed the console the moment the title jingle started. Data already in
   shape is used as is; anything else is copied out, padded with ADPCM silence. */
static const uint8_t *align_stereo(const uint8_t *src, size_t size, size_t *half_out) {
    size_t half = size / 2, h = (half + 31) & ~(size_t)31;
    *half_out = h;
    if(!src || (h == half && !((uintptr_t)src & 3)))
        return src;
    uint8_t *buf = memalign(32, h * 2);
    if(!buf)
        return NULL;
    memcpy(buf, src, half);
    memset(buf + half, 0x80, h - half);
    memcpy(buf + h, src + half, half);
    memset(buf + h + half, 0x80, h - half);
    printf("dcsplat: realigned a %u-byte stream\n", (unsigned)size);
    return buf;
}

static void music_load(void) {
    size_t size = 0, jsize = 0, s2 = 0;
    music_enc[0] = load_asset("music.adpcm", &size);
    if(!music_enc[0]) {
        warn("MUSIC.ADPCM MISSING");
        return;
    }
    music_enc[1] = load_asset("musicb.adpcm", &s2);
    if(s2 != size)
        music_enc[1] = NULL;
    size_t h2 = 0;
    music_enc[0] = align_stereo(music_enc[0], size, &music_half);
    music_enc[1] = align_stereo(music_enc[1], size, &h2);
    if(!music_enc[0]) {
        warn("MUSIC: OUT OF MEMORY");
        return;
    }
    music_data = music_enc[0];
    if(snd_stream_init() < 0) {
        warn("SOUND INIT FAILED");
        music_data = NULL;
        return;
    }
    /* the title jingle, played through the same stream */
    jingle_enc[0] = load_asset("jingle.adpcm", &jsize);
    jingle_enc[1] = load_asset("jingleb.adpcm", &s2);
    if(s2 != jsize)
        jingle_enc[1] = NULL;
    jingle_enc[0] = align_stereo(jingle_enc[0], jsize, &jingle_half);
    jingle_enc[1] = align_stereo(jingle_enc[1], jsize, &h2);
    jingle_data = jingle_enc[0];
    music_stream = snd_stream_alloc(NULL, SND_STREAM_BUFFER_MAX_ADPCM);
    if(music_stream == SND_STREAM_INVALID) {
        music_data = NULL;
        return;
    }
    snd_stream_set_callback_direct(music_stream, music_fill);
}

/* Title: start the stream on the jingle. */
static uint64_t jingle_end_ms;            /* when the jingle has finished playing */
static int music_deferred;                /* music_start waits for the jingle */
static void music_begin(void);

static void __attribute__((unused)) jingle_play(void) {
    if(!music_data || !jingle_data || music_playing)
        return;
    /* two ADPCM samples a byte; plus the stream's prefill latency */
    jingle_end_ms = timer_ms_gettime64() + (uint64_t)jingle_half * 2 * 1000 / MUSIC_RATE + 300;
    printf("dcsplat: jingle from %lu ms to %lu ms\n", (unsigned long)timer_ms_gettime64(),
           (unsigned long)jingle_end_ms);
    music_src = SRC_JINGLE;
    jingle_pos = 0;
    snd_stream_volume(music_stream, JINGLE_VOL);
    snd_stream_start_adpcm(music_stream, MUSIC_RATE, 1);
    music_playing = 1;
}

/* After the title: switch the stream to the loop (or start it), fading in
   from silence. The volume is 0 at the switch, so the change of source and
   decoder state can't be heard. (Both unused in the screenshot build.) */
static void __attribute__((unused)) music_start(void) {
    if(!music_data)
        return;
    /* Leaving the title early mustn't cut the jingle off: let it finish
       (its last 2.5 s fade out on their own) and start the music after. */
    if(music_playing && music_src != SRC_MUSIC && timer_ms_gettime64() < jingle_end_ms) {
        music_deferred = 1;
        return;
    }
    music_begin();
}

static void music_begin(void) {
    printf("dcsplat: music begins at %lu ms\n", (unsigned long)timer_ms_gettime64());
    music_deferred = 0;
    snd_stream_volume(music_stream, 0);
    music_sent = 0;
    music_fade = 0.0f;
    music_pos = 0;
    music_src = SRC_MUSIC;
    if(!music_playing) {
        snd_stream_start_adpcm(music_stream, MUSIC_RATE, 1);
        music_playing = 1;
    }
}

/* A/B the music encoding: restart the stream on the other data from the same
   position, fading in from silence (a restart resets the decoder, so the
   first moments are mismatched; they play at volume 0). */
static void music_switch_variant(void) {
    if(!music_enc[1] || !music_playing)
        return;
    music_variant = !music_variant;
    music_data = music_enc[music_variant];
    if(jingle_enc[music_variant])
        jingle_data = jingle_enc[music_variant];
    snd_stream_stop(music_stream);
    snd_stream_volume(music_stream, 0);
    music_sent = 0;
    music_fade = 0.0f;
    snd_stream_start_adpcm(music_stream, MUSIC_RATE, 1);
}

static void render_loading(float p, float t);

/* Called through a scene load: keep the music fed, and once the load has
   taken a moment, show the loading screen at up to 30 fps. */
static void load_progress(float p) {
    static uint64_t last_frame;
    heartbeat++;
    if(music_playing)
        snd_stream_poll(music_stream);
#ifdef DCSPLAT_LOAD_TEST
    thd_sleep(40);                          /* as slow as an SD card, roughly */
#endif
    uint64_t now = timer_ms_gettime64();
    if(now - load_start_ms < 150 || now - last_frame < 33)
        return;
    last_frame = now;
    render_loading(p, (float)(now - load_start_ms) / 1000.0f);
}

/* Keep the stream fed and fade towards on/off: in over 4 s, out over 1 s. */
static void music_update(float dt) {
    if(!music_playing)
        return;
    snd_stream_poll(music_stream);
    if(music_deferred) {
        if(timer_ms_gettime64() < jingle_end_ms)
            return;                         /* the jingle is still playing out */
        music_begin();
    }
    float target = music_on ? 1.0f : 0.0f;
    if(music_fade < target) music_fade = fminf(target, music_fade + dt / 4.0f);
    else if(music_fade > target) music_fade = fmaxf(target, music_fade - dt);
    int vol = (int)(MUSIC_VOL * music_fade * music_fade);   /* gentle, roughly perceptual */
    if(vol != music_sent) {
        snd_stream_volume(music_stream, vol);
        music_sent = vol;
    }
}

/* ------------------------------------------------------------------------ */
/* Input                                                                     */
/* ------------------------------------------------------------------------ */

/* Attract mode: with no input for this long, move on to the next scene. */
#define ATTRACT_MS 12000
static uint64_t last_input_ms;

/* The buttons, debounced. A thread samples the pad every 5 ms, and a button
   only changes state once the new state has held for PAD_DEBOUNCE_MS: a pad
   on the console sent short phantom B presses, which flicked the HUD on and
   off and skipped the title. Each phantom press is counted for the HUD. */
#define PAD_DEBOUNCE_MS 40
static volatile uint32_t pad_buttons;

static void *pad_thread(void *arg) {
    uint32_t stable = 0, pending = 0;
    uint64_t since[32] = {0};
    (void)arg;
    for(;;) {
        maple_device_t *dev = maple_enum_type(0, MAPLE_FUNC_CONTROLLER);
        cont_state_t *st = dev ? (cont_state_t *)maple_dev_status(dev) : NULL;
        uint32_t raw = st ? st->buttons : 0, diff = raw ^ stable;
        uint64_t t = timer_ms_gettime64();
        for(int b = 0; b < 32; b++) {
            uint32_t m = 1u << b;
            if(diff & m) {
                if(!(pending & m)) { pending |= m; since[b] = t; }
                else if(t - since[b] >= PAD_DEBOUNCE_MS) { stable ^= m; pending &= ~m; }
            } else if(pending & m) {
                pending &= ~m;
                if(!(stable & m))
                    pad_glitches++;            /* a press too short to be real */
            }
        }
        pad_buttons = stable;
        thd_sleep(5);
    }
    return NULL;
}

static int handle_input(void) {
    static uint32_t prev;
    maple_device_t *dev = maple_enum_type(0, MAPLE_FUNC_CONTROLLER);
    if(!dev)
        return 0;
    cont_state_t *st = (cont_state_t *)maple_dev_status(dev);
    if(!st)
        return 0;

    static int prev_start_held;
    uint32_t now = pad_buttons, pressed = now & ~prev;
    prev = now;
    if(now || st->ltrig > 8 || st->rtrig > 8 || abs(st->joyx) > 12 || abs(st->joyy) > 12)
        last_input_ms = timer_ms_gettime64();

    const uint32_t reset = CONT_A | CONT_B | CONT_X | CONT_Y | CONT_START;
    if((now & reset) == reset)
        return 1;                           /* A+B+X+Y+Start: the Dreamcast soft reset */
    /* A: tap for the automatic camera, hold for a second for 320x240 */
    {
        static uint64_t a_down;
        static int a_used, a_held;
        uint64_t t = timer_ms_gettime64();
        if(pressed & CONT_A) { a_down = t; a_used = 0; }
        if((now & CONT_A) && !a_used && t - a_down > 900) {
            set_resolution(!lowres);
            a_used = 1;
        }
        if(!(now & CONT_A) && a_held && !a_used) {
            director_on = !director_on;
            if(director_on) director_reset();  /* carry on from where the camera is */
        }
        a_held = (now & CONT_A) != 0;
    }
    /* B: tap for the HUD, hold for a second to switch the music on/off */
    {
        static uint64_t b_down;
        static int b_used, b_held;
        uint64_t t = timer_ms_gettime64();
        if(pressed & CONT_B) { b_down = t; b_used = 0; }
        if((now & CONT_B) && !b_used && t - b_down > 900) {
            music_on = !music_on;
            b_used = 1;
        }
        if(!(now & CONT_B) && b_held && !b_used) {
            show_hud = !show_hud;
            hud_toggles++;
        }
        b_held = (now & CONT_B) != 0;
    }
    /* X: tap for the glass case, hold for the splat extent (A/B) */
    {
        static uint64_t x_down;
        static int x_used, x_held;
        uint64_t t = timer_ms_gettime64();
        if(pressed & CONT_X) { x_down = t; x_used = 0; }
        if((now & CONT_X) && !x_used && t - x_down > 900) {
            set_extent(sigma_k < 2.25f ? 2.5f : 2.0f);
            note_event("EXTENT %d", (int)(sigma_k * 10.0f + 0.5f));
            x_used = 1;
        }
        if(!(now & CONT_X) && x_held && !x_used) {
            show_case = !show_case;
            note_event("CASE %d", show_case);
        }
        x_held = (now & CONT_X) != 0;
    }
    /* Start: tap for splat size, hold for a second to switch the sort mode */
    {
        static uint64_t start_down;
        static int start_used;
        uint64_t t = timer_ms_gettime64();
        if(pressed & CONT_START) { start_down = t; start_used = 0; }
        if((now & CONT_START) && !start_used && t - start_down > 900) {
            sort_mode = !sort_mode;
            note_event(sort_mode ? "PRESORT" : "AUTOSORT");
            start_used = 1;
        }
        if(!(now & CONT_START) && (prev_start_held) && !start_used)
        { size_mode = (size_mode + 1) % 3; note_event("SIZE %d", size_mode); }
        prev_start_held = (now & CONT_START) != 0;
    }
    /* Y: tap for the light mode, hold for the music encoding (A/B) */
    {
        static uint64_t y_down;
        static int y_used, y_held;
        uint64_t t = timer_ms_gettime64();
        if(pressed & CONT_Y) { y_down = t; y_used = 0; }
        if((now & CONT_Y) && !y_used && t - y_down > 900) {
            music_switch_variant();
            y_used = 1;
        }
        if(!(now & CONT_Y) && y_held && !y_used)
        { light_mode = (light_mode + 1) % LIGHT_MODES; note_event("LIGHT %d", light_mode); }
        y_held = (now & CONT_Y) != 0;
    }
    if(pressed & CONT_DPAD_RIGHT) request_scene(+1, 1);
    if(pressed & CONT_DPAD_LEFT)  request_scene(-1, 1);

    /* Up: more detail, down: faster. From least to most detail the steps
       are 30, 20, 15 and 10 fps targets, then all splats. */
    {
        static const int order[DETAIL_LEVELS] = { 3, 2, 1, 0, DETAIL_ALL };
        int k = 0;
        while(order[k] != detail_level) k++;
        if((pressed & CONT_DPAD_UP) && k < DETAIL_LEVELS - 1) detail_level = order[k + 1];
        if((pressed & CONT_DPAD_DOWN) && k > 0) detail_level = order[k - 1];
        if(pressed & (CONT_DPAD_UP | CONT_DPAD_DOWN)) note_event("DETAIL %d", detail_level);
    }

    int jx = st->joyx, jy = st->joyy;
    if(jx > -12 && jx < 12) jx = 0;
    if(jy > -12 && jy < 12) jy = 0;
    if(jx || jy || st->ltrig > 8 || st->rtrig > 8)
        director_on = 0;                    /* the pad takes over the camera */
    cam_az += jx * 0.0004f;
    cam_el += jy * 0.0003f;
    if(cam_el < -0.2f) cam_el = -0.2f;
    if(cam_el > 1.4f) cam_el = 1.4f;

    cam_dist += (st->ltrig - st->rtrig) * 0.0003f;
    if(cam_dist < 0.5f) cam_dist = 0.5f;
    if(cam_dist > 20.0f) cam_dist = 20.0f;
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Benchmark: every scene from its default camera, in PowerVR autosort and   */
/* CPU presort, about 3 s each. Then a table to photograph (also on serial). */
/* ------------------------------------------------------------------------ */

typedef struct { float fps, cpu, gpu; int opb_k; } bench_cell_t;
static bench_cell_t bench_res[MAX_SCENES][2];
static char bench_names[MAX_SCENES][13];
static int bench_on, bench_scene, bench_cfg, bench_frames;
static float bench_t, bench_cpu, bench_gpu;
static int bench_opb;
#define BENCH_SETTLE 1.2f
#define BENCH_MEASURE 3.0f

static void bench_enter_scene(int idx) {
    load_scene(idx);
    director_reset();
    apply_fog();
    trans_state = TRANS_NONE;
    clip_y = 1e30f;
}

static void bench_start(void) {
    bench_on = 1;
    detail_level = DETAIL_ALL;              /* measure the whole scene */
    bench_scene = 0;
    bench_cfg = 0;
    bench_t = 0.0f;
    director_on = 0;
    show_hud = 1;
    light_mode = LIGHT_DIFFUSE;             /* the default, as people will see it */
    show_case = 1;
    size_mode = 0;
    set_extent(SIGMA_K);
    sort_mode = 0;
    bench_enter_scene(0);
}

/* Called once per frame with that frame's stats. Returns 1 when finished. */
static int bench_update(float dt, const pvr_stats_t *st) {
    bench_t += dt;
    if(bench_t < BENCH_SETTLE) {
        bench_frames = 0; bench_cpu = bench_gpu = 0.0f; bench_opb = 0;
        return 0;
    }
    bench_frames++;
    bench_cpu += cpu_ms;
    bench_gpu += (float)(st->rnd_last_time / 1000) / 1000.0f;
    if((int)st->opb_overflow_used > bench_opb) bench_opb = (int)st->opb_overflow_used;
    if(bench_t < BENCH_SETTLE + BENCH_MEASURE)
        return 0;

    snprintf(bench_names[bench_scene], sizeof(bench_names[0]), "%.12s", scene_title);
    bench_cell_t *c = &bench_res[bench_scene][bench_cfg];
    c->fps = bench_frames / (bench_t - BENCH_SETTLE);
    c->cpu = bench_cpu / bench_frames;
    c->gpu = bench_gpu / bench_frames;
    c->opb_k = bench_opb / 1024;
    printf("BENCH %d %s %s fps %.1f cpu %.2f gpu %.2f opb %dK\n", bench_scene + 1, scene_title,
           bench_cfg ? "presort" : "autosort", (double)c->fps, (double)c->cpu, (double)c->gpu, c->opb_k);
    bench_t = 0.0f;
    if(++bench_scene < scene_count) {
        bench_enter_scene(bench_scene);
        return 0;
    }
    /* end of a pass: pass 1 is autosort, pass 2 presort. The table is shown
       after each, so pass 1's numbers survive even if presort misbehaves. */
    return 1;
}

/* After a pass's results: start pass 2 (presort), or finish. */
static int bench_next_pass(void) {
    if(bench_cfg == 1)
        return 0;
    bench_cfg = 1;
    sort_mode = 1;
    bench_scene = 0;
    bench_t = 0.0f;
    bench_enter_scene(0);
    return 1;
}


/* The results table, until a button is pressed. */
static void bench_results(int pass) {
    pvr_set_bg_color(TITLE_BG);
    int held = 1;
    for(;;) {
        int any = pad_buttons != 0;
        if(any && !held)
            break;
        held = any;
#ifdef DCSPLAT_AUTOBENCH
        static int shown;
        if(++shown > 120) { printf("BENCH DONE\n"); break; }
#endif
        if(music_playing)
            snd_stream_poll(music_stream);
        frame_wait();
        pvr_scene_begin();
        pvr_list_begin(PVR_LIST_OP_POLY);
        pvr_prim(&hud_hdr, sizeof(hud_hdr));
        hud_text(16, 12, "BENCHMARK       AUTOSORT         PRESORT", 0xffffc83d);
        hud_text(16, 30, "SCENE         FPS  CPU  GPU    FPS  CPU  GPU  OPB", 0xffffc83d);
        char line[80];
        for(int i = 0; i < scene_count; i++) {
            const bench_cell_t *a = &bench_res[i][0], *b = &bench_res[i][1];
            if(pass == 0)
                snprintf(line, sizeof(line), "%-12.12s %4.1f %4.1f %4.1f      -    -    -  %dK",
                         bench_names[i], (double)a->fps, (double)a->cpu, (double)a->gpu, a->opb_k);
            else
                snprintf(line, sizeof(line), "%-12.12s %4.1f %4.1f %4.1f   %4.1f %4.1f %4.1f  %dK",
                         bench_names[i], (double)a->fps, (double)a->cpu, (double)a->gpu,
                         (double)b->fps, (double)b->cpu, (double)b->gpu,
                         a->opb_k > b->opb_k ? a->opb_k : b->opb_k);
            hud_text(16, 56 + i * 22, line, 0xfff0f4f8);
        }
        hud_text(16, 56 + scene_count * 22 + 12, pass == 0 ?
                 "PHOTOGRAPH, THEN PRESS A BUTTON FOR PRESORT" :
                 "TIMES IN MS. PHOTOGRAPH, THEN PRESS A BUTTON", 0xff90c0ff);
        pvr_list_finish();
        if(PT_LIST_ON) pvr_list_begin(PVR_LIST_PT_POLY);
        if(PT_LIST_ON) pvr_list_finish();
        pvr_list_begin(PVR_LIST_TR_POLY);
        pvr_list_finish();
        pvr_scene_finish();
    }
    pvr_set_bg_color(SCENE_BG);
}

/* ------------------------------------------------------------------------ */
/* Crash screen: on a CPU exception or a failed assert, paint the cause      */
/* straight into the framebuffer being displayed and stop. It uses no PVR,   */
/* no locks, no BIOS font and no printf, so it works however badly things    */
/* broke. On a TV there's no serial console, so this is the crash log.       */
/* ------------------------------------------------------------------------ */
static const char crash_chars[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ:.-/_";
static const uint16_t crash_font[] = {   /* 3x5, one octal digit per row */
    075557, 026227, 071747, 071717, 055711, 074717, 074757, 071122, 075757, 075717,
    025755, 065656, 034443, 065556, 074647, 074644, 034553, 055755, 072227, 011152,
    055655, 044447, 057755, 065555, 025552, 065644, 025563, 065655, 034216, 072222,
    055557, 055552, 055775, 055255, 055222, 071247,
    002020, 000002, 000700, 011244, 000007 };
static uint16_t *crash_fb;
static int crash_y, crash_scale = 3;      /* 3: 9x15 glyphs 12 px apart; 2: 6x10, 8 apart */
static int crash_w = 640, crash_h = 480;  /* the displayed mode; at 320x240 all is halved */
#define CRASH_GAP(n) ((n) * crash_w / 640)
static const char *crash_title = "DCSPLAT CRASHED - PLEASE PHOTOGRAPH";
#ifdef DCSPLAT_PVRTEST
static void pvrtest_table(void);
#endif

static void crash_line(const char *str, uint16_t col) {
    const int s = crash_w == 640 ? crash_scale : crash_scale == 3 ? 2 : 1;
    int x = CRASH_GAP(crash_scale == 3 ? 24 : 8);
    for(; *str && x < crash_w - 4 * s; str++, x += 4 * s) {
        char c = *str;
        if(c >= 'a' && c <= 'z')
            c -= 32;
        const char *f = strchr(crash_chars, c);
        if(!f || !c)
            continue;
        uint16_t g = crash_font[f - crash_chars];
        for(int r = 0; r < 5; r++)
            for(int b = 0; b < 3; b++)
                if(g >> ((4 - r) * 3 + (2 - b)) & 1)
                    for(int yy = 0; yy < s; yy++)
                        for(int xx = 0; xx < s; xx++)
                            crash_fb[(crash_y + r * s + yy) * crash_w + x + b * s + xx] = col;
    }
    crash_y += CRASH_GAP(crash_scale == 3 ? 24 : 14);
}

/* v in decimal, right-aligned in w characters */
__attribute__((unused)) static char *crash_num(char *d, uint32_t v, int w) {
    char tmp[12];
    int n = 0;
    do { tmp[n++] = '0' + v % 10; v /= 10; } while(v && n < 10);
    while(w-- > n)
        *d++ = ' ';
    while(n)
        *d++ = tmp[--n];
    *d = 0;
    return d;
}

static char *crash_hex(char *d, uint32_t v) {
    for(int i = 7; i >= 0; i--)
        *d++ = "0123456789ABCDEF"[(v >> (i * 4)) & 15];
    *d = 0;
    return d;
}

static void crash_kv(const char *k, uint32_t v) {
    char buf[40], *d = buf;
    while(*k)
        *d++ = *k++;
    crash_hex(d, v);
    crash_line(buf, 0xffff);
}

static void crash_begin(const char *what) {
    irq_disable();
    /* Draw at whatever mode is showing (no vid_set_mode here: it logs,
       which can stall with interrupts off). */
    crash_w = vid_mode->width == 320 ? 320 : 640;
    crash_h = crash_w == 320 ? 240 : 480;
    crash_fb = (uint16_t *)(0xa5000000 | (PVR_GET(PVR_FB_ADDR) & 0x7fffff));
    for(int i = 0; i < crash_w * crash_h; i++)
        crash_fb[i] = 0x3000;             /* dark red */
    crash_y = CRASH_GAP(what ? 40 : 16);
    crash_line(crash_title, 0xffe0);
    crash_y += CRASH_GAP(8);
    if(what) {
        crash_line(what, 0xfbe0);
        crash_y += CRASH_GAP(8);
    }
}

static void crash_halt(void) {
#ifdef DCSPLAT_PVRTEST
    pvrtest_table();
#endif
    if(event_n) {
        crash_y += CRASH_GAP(4);
        crash_line("LAST EVENTS (FRAME, WHAT):", 0xffe0);
        for(int i = event_n > EVENTS ? event_n - EVENTS : 0; i < event_n; i++)
            crash_line(events[i % EVENTS], 0xc618);
    }
    crash_y += CRASH_GAP(8);
    crash_line("BUILD " __DATE__, 0x8410);
    for(;;) { }
}

/* Likely return addresses: words on the stack that point into our code.
   Look each one up with $KOS_ADDR2LINE -f -e dcsplat.elf <address>. */
static void crash_stack(uint32_t sp_addr) {
    char buf[2][64], *d = buf[0];
    const uint32_t *sp = (const uint32_t *)(sp_addr & ~3u);
    int found = 0;
    for(int i = 0; i < 512 && found < 8; i++) {
        uint32_t w = sp[i];
        if(w >= 0x8c010000 && w < (uint32_t)&_etext && !(w & 1)) {
            d = crash_hex(d, w);
            *d++ = ' ';
            if(++found == 4) {
                *d = 0;
                d = buf[1];
            }
        }
    }
    *d = 0;
    if(found < 4)
        buf[1][0] = 0;
    crash_line("STACK", 0xffff);
    crash_line(buf[0], 0xffff);
    crash_line(buf[1], 0xffff);
}

static void crash_exception(irq_t code, irq_context_t *ctx, void *data) {
    (void)data;
    uint32_t evt = code == EXC_DOUBLE_FAULT ? *(volatile uint32_t *)0xff000024 : code;
    const char *name = "CPU EXCEPTION";
    switch(evt) {
        case 0x0e0: name = "ADDRESS ERROR ON READ"; break;
        case 0x100: name = "ADDRESS ERROR ON WRITE"; break;
        case 0x180: name = "ILLEGAL INSTRUCTION"; break;
        case 0x1a0: name = "ILLEGAL SLOT INSTRUCTION"; break;
        case 0x040: case 0x060: name = "TLB MISS"; break;
        case 0x0a0: case 0x0c0: name = "PROTECTION VIOLATION"; break;
        case 0x120: name = "FPU EXCEPTION"; break;
    }
    crash_begin(name);
    if(code == EXC_DOUBLE_FAULT)
        crash_line("DOUBLE FAULT", 0xfbe0);
    crash_kv("EVENT ", evt);
    crash_kv("PC    ", ctx->pc);
    crash_kv("PR    ", ctx->pr);
    crash_kv("ADDR  ", *(volatile uint32_t *)0xff00000c);   /* TEA */
    crash_kv("SP    ", ctx->r[15]);
    crash_kv("R4    ", ctx->r[4]);
    crash_kv("R5    ", ctx->r[5]);
    crash_stack(ctx->r[15]);
    crash_halt();
}

static void crash_assert(const char *file, int line, const char *expr, const char *msg, const char *func) {
    (void)func;
    crash_begin("ASSERT FAILED");
    const char *b = strrchr(file, '/');
    crash_line(b ? b + 1 : file, 0xffff);
    char num[24] = "LINE ", *d = num + 5, tmp[12];
    int n = 0;
    do { tmp[n++] = '0' + line % 10; line /= 10; } while(line > 0 && n < 10);
    while(n)
        *d++ = tmp[--n];
    *d = 0;
    crash_line(num, 0xffff);
    crash_line(expr ? expr : "", 0xffff);
    crash_line(msg ? msg : "", 0xffff);
    crash_halt();
}

/* Watchdog thread: if no frame starts for 10 s (20 s before the first one,
   while loading), show where the main thread is stuck. It can't catch a
   hang with interrupts off, but then the thread scheduler is stuck too. */
static kthread_t *main_thread;
static void *watchdog(void *arg) {
    (void)arg;
    uint32_t last = heartbeat;
    int still = 0;
    for(;;) {
        thd_sleep(1000);
        if(heartbeat != last) {
            last = heartbeat;
            still = 0;
            continue;
        }
        if(++still < (last ? 10 : 20))
            continue;
        const irq_context_t *c = &main_thread->context;
        crash_begin(last ? "HUNG - NO NEW FRAME FOR 10 S" : "HUNG BEFORE THE FIRST FRAME");
        crash_kv("FRAMES ", last);
        crash_kv("PC    ", c->pc);
        crash_kv("PR    ", c->pr);
        crash_kv("SP    ", c->r[15]);
        crash_stack(c->r[15]);
        crash_halt();
    }
    return NULL;
}

/* The PowerVR took no new frame for 5 s: it has stopped. */
static void pvr_stalled(void) {
    char buf[48];
    crash_begin("GRAPHICS CHIP STOPPED");
    snprintf(buf, sizeof(buf), "SCENE %d  SPLATS %d  CAP %d", scene_index + 1, last_drawn, detail_cap);
    crash_line(buf, 0xffff);
    snprintf(buf, sizeof(buf), "%s  %dX%d  EXTENT %d  SIZE %d", sort_mode ? "PRESORT" : "AUTOSORT",
             lowres ? 320 : 640, lowres ? 240 : 480, (int)(sigma_k * 10.0f + 0.5f), size_mode);
    crash_line(buf, 0xffff);
    snprintf(buf, sizeof(buf), "LIGHT %d  CASE %d  TRANS %d", light_mode, show_case, trans_state);
    crash_line(buf, 0xffff);
    snprintf(buf, sizeof(buf), "ERR %lu %lu %lu %lu %lu %lu", (unsigned long)pvr_errs[0],
             (unsigned long)pvr_errs[1], (unsigned long)pvr_errs[2], (unsigned long)pvr_errs[3],
             (unsigned long)pvr_errs[4], (unsigned long)pvr_errs[5]);
    crash_line(buf, 0xffff);
    crash_halt();
}

static void crash_install(void) {
    irq_set_handler(EXC_UNHANDLED_EXC, crash_exception, NULL);
    irq_set_handler(EXC_DOUBLE_FAULT, crash_exception, NULL);
    assert_set_handler(crash_assert);
    main_thread = thd_get_current();
    thd_create(1, watchdog, NULL);
    thd_create(1, pad_thread, NULL);
}

/* Something essential failed: say so on screen, forever. */
static void fatal_screen(const char *msg) {
    printf("FATAL: %s\n", msg);
    pvr_set_bg_color(TITLE_BG);
    for(;;) {
        frame_wait();
        pvr_scene_begin();
        pvr_list_begin(PVR_LIST_OP_POLY);
        pvr_prim(&hud_hdr, sizeof(hud_hdr));
        hud_text_centred(200, "DCSPLAT CANNOT START", 0xffffc83d);
        hud_text_centred(230, msg, 0xffff6060);
        hud_text_centred(260, title_url, 0xfff0f4f8);
        pvr_list_finish();
        if(PT_LIST_ON) pvr_list_begin(PVR_LIST_PT_POLY);
        if(PT_LIST_ON) pvr_list_finish();
        pvr_list_begin(PVR_LIST_TR_POLY);
        pvr_list_finish();
        pvr_scene_finish();
    }
}

#ifdef DCSPLAT_SHOTS
/* ------------------------------------------------------------------------ */
/* Screenshot tour (build with -DDCSPLAT_SHOTS): visits fixed camera views,  */
/* then prints the finished frame over serial as base64 RGB565 for          */
/* tools/grab_shots.py. Needs Flycast's full framebuffer emulation.         */
/* ------------------------------------------------------------------------ */

/* Each view names its scene by file (a romdisk with only some scenes in it
   skips the rest: all of them don't fit in RAM together). */
typedef struct { const char *scene; float az, el, dist_mul; int light; const char *name; } shot_view_t;
static const shot_view_t shot_views[] = {
    { "plush", 0.60f, 0.36f, 1.18f, LIGHT_DIFFUSE, "plush" },
    { "plush", 0.62f, 0.10f, 0.82f, LIGHT_DIFFUSE, "plush-closeup" },
    { "splat-garden", 0.60f, 0.30f, 1.00f, LIGHT_OFF,     "splat-garden" },
    { "sneaker", 0.90f, 0.38f, 1.18f, LIGHT_DIFFUSE, "sneaker" },
    { "bonsai", 0.60f, 0.30f, 1.60f, LIGHT_DIFFUSE, "bonsai" },
    { "bicycle", 1.57f, 0.36f, 1.20f, LIGHT_DIFFUSE, "bicycle" },
    { "kitchen", 2.10f, 0.40f, 1.20f, LIGHT_DIFFUSE, "kitchen" },
    { "garden-tight", 2.10f, 0.40f, 1.20f, LIGHT_DIFFUSE, "garden-table" },
    { "garden-wide", 0.00f, 0.30f, 1.00f, LIGHT_OFF,     "garden-wide" },
    { "living-room", 3.14f, 0.30f, 1.00f, LIGHT_OFF,     "living-room" },
    { "living-room", 3.14f, 0.30f, 1.00f, LIGHT_DIFFUSE, "living-room-lamp" },
    { "playroom", 3.14f, 0.30f, 1.00f, LIGHT_OFF,     "playroom" },
    { "jellyfish", 0.50f, 0.15f, 1.00f, LIGHT_DIFFUSE, "jellyfish" },
    { "fireworks", 0.00f, 0.10f, 1.00f, LIGHT_OFF,     "fireworks" },
    { "aurora", 0.00f, 0.05f, 1.00f, LIGHT_OFF,     "aurora" },
};
#define SHOT_COUNT_VIEWS (int)(sizeof(shot_views) / sizeof(shot_views[0]))

static void dump_front_buffer(const char *name) {
    static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    /* front buffer: KOS returns its address in the interleaved texture view
       (offset * 2); the pixels themselves are linear at the same offset in
       the 0xa5000000 view, where KOS's own vram_s points */
    uint32_t off = ((uint32_t)pvr_get_front_buffer() - 0xa5000000u) / 2u;
    const uint8_t *fb = (const uint8_t *)(0xa5000000u + off);
    printf("SHOT %s 640 480\n", name);
    char line[80];
    int n = 640 * 480 * 2, k = 0;
    for(int i = 0; i < n; i += 3) {
        uint32_t v = (uint32_t)fb[i] << 16 | (uint32_t)(i + 1 < n ? fb[i + 1] : 0) << 8 |
                     (uint32_t)(i + 2 < n ? fb[i + 2] : 0);
        line[k++] = b64[(v >> 18) & 63]; line[k++] = b64[(v >> 12) & 63];
        line[k++] = b64[(v >> 6) & 63];  line[k++] = b64[v & 63];
        if(k == 76) { line[k] = 0; printf("~%s\n", line); k = 0; }
    }
    if(k) { line[k] = 0; printf("~%s\n", line); }
    printf("ENDSHOT\n");
}

/* Returns 1 when the tour is over. */
static int shots_update(float dt) {
    static int idx = -1;
    static float wait;
    if(idx < 0 || wait <= 0.0f) {
        if(idx >= 0)
            dump_front_buffer(shot_views[idx].name);
        int sc = -1;
        while(sc < 0) {
            if(++idx >= SHOT_COUNT_VIEWS)
                return 1;
            for(int i = 0; i < scene_count; i++)
                if(strstr(scene_paths[i], shot_views[idx].scene))
                    sc = i;
        }
        const shot_view_t *v = &shot_views[idx];
        if(sc != scene_index)
            load_scene(sc);
        director_on = 0;
        show_hud = 0;
#ifdef DCSPLAT_SHOTS_PRESORT
        sort_mode = 1;
#endif
        trans_state = TRANS_NONE;
        light_mode = v->light;
        lit_valid = 0;
        apply_fog();
        cam_az = v->az; cam_el = v->el;
        cam_dist = cam_default[2] * v->dist_mul; cam_ty = cam_default[3];
        wait = 1.5f;                                   /* let lighting and buffers settle */
    }
    wait -= dt;
    return 0;
}
#endif

/* ------------------------------------------------------------------------ */

#ifdef DCSPLAT_PVRTEST
/* ------------------------------------------------------------------------ */
/* PVR self-test (-DDCSPLAT_PVRTEST): for each PVR configuration, draw the   */
/* title and then the scene at rising splat counts for a few seconds each,  */
/* counting frames sent, frames the PVR finished, 100 ms stalls and the     */
/* PVR's error interrupts. Then the table goes on screen to photograph.    */
/* ------------------------------------------------------------------------ */
typedef struct { const char *name; float secs; int splats, scene; } pvrtest_stage_t;
/* plush (scene 1) and the splat garden (scene 2), from their default cameras */
static const pvrtest_stage_t pvrtest_stages[] = {
    { "PL4K", 3.0f, 4000, 0 }, { "PLALL", 3.5f, -2, 0 }, { "GDALL", 3.5f, -2, 1 },
};
#define PVRTEST_STAGES (int)(sizeof(pvrtest_stages) / sizeof(pvrtest_stages[0]))
typedef struct { uint32_t frames, renders, timeouts, errs[6], vtx, ovf, rnd_ms; int done; } pvrtest_res_t;
static pvrtest_res_t pvrtest_res[PVRTEST_CFGS][PVRTEST_STAGES];

static void pvrtest_row(char *d, int c, int si) {
    const pvrtest_res_t *r = &pvrtest_res[c][si];
    const char *a = pvrtest_cfgs[c].name, *b = pvrtest_stages[si].name;
    int i = 0;
    for(; a[i] && i < 8; i++) *d++ = a[i];
    for(; i < 9; i++) *d++ = ' ';
    for(i = 0; b[i]; i++) *d++ = b[i];
    for(; i < 5; i++) *d++ = ' ';
    d = crash_num(d, r->frames, 5);
    d = crash_num(d, r->renders, 6);
    d = crash_num(d, r->timeouts, 6);
    for(int e = 0; e < 6; e++)
        d = crash_num(d, r->errs[e], 4);
    d = crash_num(d, r->vtx / 1024, 6);
    d = crash_num(d, r->ovf / 1024, 5);
    d = crash_num(d, r->rnd_ms, 6);
}

static void pvrtest_table(void) {
    char line[100];
    crash_scale = 2;
    crash_line("CONFIG   STAGE SENT DRAWN STALL ISP STR PRM OPB TAI TAO  VTXK OVFK AVGMS", 0xffe0);
    for(int c = 0; c < PVRTEST_CFGS; c++)
        for(int si = 0; si < PVRTEST_STAGES; si++)
            if(pvrtest_res[c][si].done) {
                pvrtest_row(line, c, si);
                crash_line(line, si == 0 ? 0xffff : 0xc618);
            }
    crash_scale = 3;
}

static void pvrtest_run(void) {
    pvr_stats_t stats;
    uint64_t start = timer_ms_gettime64();
    trans_state = TRANS_NONE;              /* no scan-line transition in the way */
    detail_level = DETAIL_ALL;
    detail_cap = MAX_SPLATS;
    for(int c = 0; c < PVRTEST_CFGS; c++) {
        gauss_size = pvrtest_cfgs[c].tex;
        gauss_filter = pvrtest_cfgs[c].filter;
        splat_clamp_r = pvrtest_cfgs[c].clamp;
        if(c > 0) {
            pvr_shutdown();
            pvrtest_ci = c;
            if(pvrtest_cfgs[c].lowres != lowres) {
                lowres = pvrtest_cfgs[c].lowres;
                res_scale = lowres ? 0.5f : 1.0f;
                vid_set_mode(lowres ? DM_320x240 : DM_640x480, PM_RGB565);
            }
            setup_pvr();
        }
        const int cap = (VBUF_SIZE - 64 * 1024) / BYTES_PER_SPLAT;
        sort_mode = pvrtest_cfgs[c].sort;
        set_extent(pvrtest_cfgs[c].sigma);
        for(int si = 0; si < PVRTEST_STAGES; si++) {
            const pvrtest_stage_t *st = &pvrtest_stages[si];
            pvrtest_res_t *r = &pvrtest_res[c][si];
            if(st->splats >= 0 || st->splats == -2) {
                if(scene_index != st->scene && st->scene < scene_count)
                    load_scene(st->scene);
                cam_az = cam_default[0]; cam_el = cam_default[1];   /* the same view every time */
                cam_dist = cam_default[2]; cam_ty = cam_default[3];
                director_on = 0;
            }
            int n = st->splats == -2 ? splat_total : st->splats;
            if(n > splat_total) n = splat_total;
            if(n > cap) n = cap;
            if(n < 0) n = 0;
            draw_count = n;
            if(st->splats == -1)
                pvr_set_bg_color(TITLE_BG);
            else
                pvr_set_bg_color(SCENE_BG);
            pvr_get_stats(&stats);
            uint32_t f0 = stats.frame_count, w0 = wait_timeouts, e0[6];
            for(int e = 0; e < 6; e++)
                e0[e] = pvr_errs[e];
            uint64_t t0 = timer_ms_gettime64(), prev = t0, rnd_sum = 0, rnd_seen = stats.rnd_last_time;
            uint32_t rnd_n = 0;
            while(timer_ms_gettime64() - t0 < (uint64_t)(st->secs * 1000.0f)) {
                uint64_t now_ms = timer_ms_gettime64();
                float dt = (float)(now_ms - prev) / 1000.0f, now = (float)(now_ms - start) / 1000.0f;
                prev = now_ms;
                if(dt > 0.1f) dt = 0.1f;
                if(music_playing)
                    snd_stream_poll(music_stream);
                pvr_get_stats(&stats);
                if(stats.vtx_buffer_used > r->vtx) r->vtx = stats.vtx_buffer_used;
                if(stats.opb_overflow_used > r->ovf) r->ovf = stats.opb_overflow_used;
                /* average render time over the stage's frames (each new one once) */
                if(stats.rnd_last_time != rnd_seen && r->frames > 0 && stats.rnd_last_time < 10000000000ull) {
                    rnd_sum += stats.rnd_last_time;
                    rnd_n++;
                }
                rnd_seen = stats.rnd_last_time;
                frame_wait();
                pvr_set_presort_mode(sort_mode);
                pvr_scene_begin();
                if(st->splats == -1) {
                    render_title(1.0f + (float)(now_ms - t0) / 1000.0f);
                }
                else {
                    if(director_on)
                        director_update(dt, now);
                    light_update(now);
                    camera_setup();
                    pvr_list_begin(PVR_LIST_OP_POLY);
                    if(has_case && show_case)
                        draw_plinth(0);
                    render_hud(&stats);
                    pvr_list_finish();
                    if(PT_LIST_ON) {
                        pvr_list_begin(PVR_LIST_PT_POLY);
                        if(has_case && show_case)
                            draw_plinth(1);
                        pvr_list_finish();
                    }
                    render_splats();
                }
                pvr_scene_finish();
                r->frames++;
            }
            pvr_get_stats(&stats);
            r->renders = stats.frame_count - f0;
            r->rnd_ms = rnd_n ? (uint32_t)(rnd_sum / rnd_n / 1000000) : 0;
            r->timeouts = wait_timeouts - w0;
            for(int e = 0; e < 6; e++)
                r->errs[e] = pvr_errs[e] - e0[e];
            r->done = 1;
            char line[100];
            pvrtest_row(line, c, si);
            printf("PVRTEST %s\n", line);
        }
    }
    crash_title = "PVR SELF-TEST DONE - PLEASE PHOTOGRAPH";
    crash_begin(NULL);
    pvrtest_table();
    crash_y += CRASH_GAP(4);
    crash_scale = 2;
    crash_line("BUILD " __DATE__, 0x8410);
    printf("PVRTEST done\n");
    for(;;) { }
}
#endif

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    crash_install();

#ifdef DCSPLAT_DIAG
    dbgio_dev_select("fb");
    DIAG("DCSPLAT DIAGNOSTIC BUILD");
    DIAG("cable %d, video mode %dx%d", vid_check_cable(), vid_mode ? vid_mode->width : -1,
         vid_mode ? vid_mode->height : -1);
#endif
#ifdef DCSPLAT_SHOTS
    /* screenshots go out over serial: run the SCIF at its fastest */
    scif_set_parameters(1562500, 1);
    scif_init();
#endif
    DIAG("allocating");
    splats = memalign(32, MAX_SPLATS * sizeof(splat_t));
    lit_cols = memalign(32, MAX_SPLATS * sizeof(uint32_t));
    sort_recs = memalign(32, MAX_SPLATS * sizeof(sorted_splat_t));
    sort_keys = malloc(MAX_SPLATS * sizeof(uint16_t));
    sort_order = malloc(MAX_SPLATS * sizeof(uint16_t));
    DIAG("setup_pvr");
    setup_pvr();                            /* first, so problems can be shown on screen */
    DIAG("pvr ready, vram free %lu KB", (unsigned long)(pvr_mem_available() / 1024));
    if(!splats || !lit_cols || !sort_recs || !sort_keys || !sort_order)
        fatal_screen("OUT OF MEMORY");
    DIAG("find_scenes");
#ifndef DCSPLAT_SHOTS
    mount_sd();                             /* the tour prints over the serial port */
#endif
    find_scenes();
    PROBE(5);
    DIAG("found %d scenes", scene_count);
    if(!scene_count)
        fatal_screen(sd_status);            /* the SD build has no scenes of its own */
    scene_index = -1;
    change_scene(+1);
    DIAG("scene loaded: %d", scene_index);
    PROBE(6);
    if(scene_index < 0)
        fatal_screen("NO SCENE WOULD LOAD");
    for(int i = 0; i < scene_count; i++) {   /* short names for the benchmark table */
        const char *n = strrchr(scene_paths[i], '/');
        n = n ? n + 1 : scene_paths[i];
        if(n[0] >= '0' && n[0] <= '9' && n[1] >= '0' && n[1] <= '9' && n[2] == '-')
            n += 3;
        snprintf(bench_names[i], sizeof(bench_names[i]), "%.12s", n);
        char *dot = strrchr(bench_names[i], '.');
        if(dot) *dot = 0;
        for(char *c = bench_names[i]; *c; c++)
            if(*c >= 'a' && *c <= 'z') *c -= 32;
    }
    trans_state = TRANS_IN;                 /* open by scanning in the first scene */
    trans_in_s = 1.4f;
    last_input_ms = timer_ms_gettime64();
    DIAG("music_load");
    music_load();
    DIAG("music %s, jingle %s", music_data ? "ok" : "none", jingle_data ? "ok" : "none");
    PROBE(7);
    {
        /* RAM left: the free heap, plus what lies between the heap's end and
           the top of the 16 MB (less the main stack). */
        struct mallinfo mi = mallinfo();
        unsigned long top = 0x8d000000UL - 64 * 1024, brk = (unsigned long)sbrk(0);
        printf("memory: program+romdisk end %p, heap %d KB used, %lu KB free\n",
               (void *)&end, mi.uordblks / 1024,
               (unsigned long)(mi.fordblks + (top > brk ? top - brk : 0)) / 1024);
    }

    printf("dcsplat: A=auto camera B=HUD X=glass case Y=light mode Start=splat size "
           "Dpad L/R=scene Dpad U/D=detail Stick=orbit L/R=zoom A+B+X+Y+Start=quit\n");

    uint64_t last_print = timer_ms_gettime64();
    uint64_t start_ms = last_print, prev_ms = last_print;

#ifndef DCSPLAT_SHOTS
    /* Title screen: the logo, the controls and the project's URL, until a
       button is pressed or TITLE_SECONDS pass. Then the first scene scans in.
       A dark slate background so the text and its shadow read clearly. */
    pvr_set_bg_color(TITLE_BG);
#ifdef DCSPLAT_START_LOWRES                 /* emulator test: start at 320x240 */
    set_resolution(1);
#endif
    DIAG("jingle_play");
#ifdef DCSPLAT_PVRTEST
    jingle_play();
    pvrtest_run();
#endif
#ifdef DCSPLAT_CRASH_TEST          /* check the crash screen: 1 assert, 2 illegal instruction, 3 hang */
    if(DCSPLAT_CRASH_TEST == 1)
        assert_msg(0, "crash screen test");
    else if(DCSPLAT_CRASH_TEST == 2)
        __asm__ volatile(".word 0xfffd");
    else
        for(volatile int spin = 1; spin; ) { }
#endif
    jingle_play();
    PROBE(8);
    DIAG("title loop");
    PROBE(9);
    for(;;) {
#ifdef DCSPLAT_SKIP_TITLE
        break;                              /* hardware test: straight to the demo */
#endif
        float t = (float)(timer_ms_gettime64() - start_ms) / 1000.0f;
        static int held = 1;                 /* ignore a button still held from boot */
        /* Only Start or A leaves the title (B, X and the D-pad don't), so a
           stray press doesn't cut the jingle short. */
        uint32_t btn = pad_buttons;
        int any = (btn & (CONT_START | CONT_A | CONT_Y)) != 0;
#ifdef DCSPLAT_AUTOBENCH
        if(t > 1.0f) { bench_start(); break; }   /* test build: straight into the benchmark */
#endif
        if(any && !held && t > 0.5f && (btn & CONT_Y)) {
            bench_start();                  /* Y on the title: run the benchmark */
            break;
        }
        if((any && !held && t > 0.5f) || t > TITLE_SECONDS)
            break;
        held = any;
        DIAG_STAGE("SOUND POLL");
        if(music_playing)
            snd_stream_poll(music_stream);  /* keep the jingle fed */
        DIAG_STAGE("SOUND POLL DONE");
        static int tf;
        if(tf < 3) DIAG("frame %d: wait_ready", tf);
        DIAG_STAGE("WAIT READY");
        frame_wait();
        DIAG_STAGE("DRAWING");
        if(tf < 3) DIAG("frame %d: scene_begin", tf);
        pvr_scene_begin();
        if(tf < 3) DIAG("frame %d: render_title", tf);
        render_title(t);
        if(tf < 3) DIAG("frame %d: scene_finish", tf);
        pvr_scene_finish();
        if(tf < 3) DIAG("frame %d: done", tf);
        tf++;
    }
    pvr_set_bg_color(SCENE_BG);  /* the scenes' near-black */
    if(!bench_on) {
        trans_state = TRANS_IN;
        trans_t = 0.0f;
    }
    last_input_ms = prev_ms = timer_ms_gettime64();
    music_start();                          /* fades in as the first scene scans in */
#else
    /* screenshot tour: grab the title screen first */
    pvr_set_bg_color(TITLE_BG);
    for(float t = 0.0f; t < 2.6f; t = (float)(timer_ms_gettime64() - start_ms) / 1000.0f) {
        frame_wait();
        pvr_scene_begin();
        render_title(t < 1.4f ? t : 1.4f);    /* 1.4 s: text shown, PRESS START lit */
        pvr_scene_finish();
    }
    frame_wait();
    dump_front_buffer("title");
    pvr_set_bg_color(SCENE_BG);
#endif

    for(;;) {
#ifdef DCSPLAT_LOAD_TEST                    /* Flycast: a scene change every 7 s */
        {
            static uint64_t next;
            uint64_t now = timer_ms_gettime64();
            if(!next) next = now + 7000;
            if(now > next) {
                next = now + 7000;
                if(scene_index == 2 && DCSPLAT_LOAD_TEST == 2)
                    pvr_stalled();          /* check the stall screen */
                request_scene(+1, 1);
            }
        }
#endif
        if(!bench_on && handle_input())
            break;

        uint64_t now_ms = timer_ms_gettime64();
        float dt = (float)(now_ms - prev_ms) / 1000.0f;
        float now = (float)(now_ms - start_ms) / 1000.0f;
        prev_ms = now_ms;
        if(dt > 0.1f) dt = 0.1f;            /* after a scene load */

        if(!bench_on && director_on && director_update(dt, now) &&
           now_ms - last_input_ms > ATTRACT_MS) {
            request_scene(+1, 0);           /* attract mode: one shot loop per scene */
        }
        transition_update(dt);
        light_update(now);
        watermark_time = now;
        music_update(dt);
#ifdef DCSPLAT_MUSICTEST
        { static int done; if(!done && now > 20.0f) { done = 1; music_switch_variant();
              printf("MUSICTEST switched to %c (B %s)\n", music_variant ? 'B' : 'A',
                     music_enc[1] ? "present" : "missing"); } }
#endif
#ifdef DCSPLAT_SHOTS
        if(shots_update(dt))
            break;
        light_pos[0] = 0.45f * cam_default[2] * cosf(1.2f);   /* a fixed, flattering lamp spot */
        light_pos[1] = cam_default[3] + 0.45f * cam_default[2] * 0.4f;
        light_pos[2] = 0.38f * cam_default[2] * sinf(1.2f);
#endif
#ifdef DCSPLAT_SELFTEST
        /* Emulator self-test: alternate the sort mode every 6 seconds. */
        sort_mode = (int)(now / 6.0f) & 1;
#endif

        pvr_stats_t stats;
        pvr_get_stats(&stats);
        detail_update(&stats);

        frame_wait();
        pvr_set_presort_mode(sort_mode);
        pvr_scene_begin();
        camera_setup();
        pvr_list_begin(PVR_LIST_OP_POLY);
        if(has_case && show_case)
            draw_plinth(0);                 /* bump pass */
        render_hud(&stats);
        pvr_list_finish();
        if(PT_LIST_ON) pvr_list_begin(PVR_LIST_PT_POLY);
        if(PT_LIST_ON && has_case && show_case)
            draw_plinth(1);                 /* marble colour pass */
        if(PT_LIST_ON) pvr_list_finish();
        uint64_t t0 = timer_us_gettime64();
        render_splats();
        cpu_ms = (float)(timer_us_gettime64() - t0) / 1000.0f;
        pvr_scene_finish();

        if(bench_on && bench_update(dt, &stats)) {
            bench_results(bench_cfg);
            if(bench_next_pass())
                continue;                   /* pass 2: presort */
            bench_on = 0;
            detail_level = DETAIL_DEFAULT;
            director_on = 1;                /* then on into the normal demo */
            director_reset();
            trans_state = TRANS_IN;
            trans_t = 0.0f;
            last_input_ms = prev_ms = timer_ms_gettime64();
        }

        if(now_ms - last_print > 2000) {
            last_print = now_ms;
            printf("fps %.1f  splats %d/%d  cpu %.2f ms  gpu %.2f ms  "
                   "opb %dK (max %dK)  light %s  shot %s  sort %s  music %luK\n",
                   (double)stats.frame_rate, last_drawn, draw_count, (double)cpu_ms,
                   (double)(stats.rnd_last_time / 1000) / 1000.0,
                   (int)(stats.opb_overflow_used / 1024),
                   (int)(stats.opb_overflow_used_max / 1024),
                   light_names[light_mode], director_on ? director_shot_name() : "MANUAL",
                   sort_mode ? "cpu" : "pvr", (unsigned long)(music_streamed / 1024));
        }
    }

    pvr_shutdown();
    return 0;
}
