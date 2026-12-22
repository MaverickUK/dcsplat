# dcsplat - Gaussian splatting on the Dreamcast
#
#   source ~/dreamcast-sdk/kos/environ.sh
#   make            build dcsplat.elf (bakes the scenes first if romdisk/ has none)
#   make scenes     re-bake every scene in tools/scenes.json into romdisk/
#   make run        build and launch in Flycast

TARGET = dcsplat.elf
OBJS = src/main.o romdisk.o
KOS_ROMDISK_DIR = romdisk
KOS_CFLAGS += -O3 -ffast-math -Wall
LIBS = -lkosfat -lsh4zam \
       -Wl,--defsym=_memcpy=_shz_memcpy,--defsym=_memset=_shz_memset,--defsym=_memmove=_shz_memmove

FLYCAST ?= $(HOME)/dreamcast-sdk/flycast/build/Flycast.app/Contents/MacOS/Flycast

all: rm-elf $(TARGET)

include $(KOS_BASE)/Makefile.rules

# Scenes are baked from tools/scenes.json (captures in ~/dreamcast-sdk/captures).
SCENE_FILES = $(wildcard romdisk/*.gsp)
ifeq ($(SCENE_FILES),)
romdisk.img: scenes
endif

scenes:
	python3 tools/bake_scenes.py

# The logo's wordmark texture (512x128 ARGB4444), drawn by tools/make_logo.py.
romdisk/logo.tex: tools/make_logo.py
	python3 tools/make_logo.py --texture $@

romdisk.img: romdisk/logo.tex

# The ambient music loop: composed by tools/make_music.py and encoded by
# tools/aica_adpcm.py (closed-loop AICA ADPCM, state-continuous across the
# loop seam), left channel then right. Takes about two minutes.
romdisk/music.adpcm: tools/make_music.py tools/aica_adpcm.py
	mkdir -p build
	python3 tools/make_music.py --adpcm $@ --wav build/music.wav --as-played build/music-as-played.wav

romdisk.img: romdisk/music.adpcm

# The title jingle: 3.8 s of AICA ADPCM, played through the music stream.
romdisk/jingle.adpcm: tools/make_music.py tools/aica_adpcm.py
	mkdir -p build
	python3 tools/make_music.py --jingle $@ --jingle-wav build/jingle.wav

romdisk.img: romdisk/jingle.adpcm

# ---- Disc ----------------------------------------------------------------
# A self-booting MIL-CD (.cdi): the program without a romdisk, and the
# scenes, music (both encodings, see tools/aica_adpcm.py) and textures as
# files on the CD. `make disc` builds build/dcsplat.cdi and build/dcsplat.iso
# (the data track, for burning with tools/burn_disc.sh).
DISC_DIR = build/disc
MKDCDISC ?= $(HOME)/dreamcast-sdk/mkdcdisc/builddir/mkdcdisc
DISC_FILES = romdisk/logo.tex romdisk/music.adpcm romdisk/jingle.adpcm \
             build/musicb.adpcm build/jingleb.adpcm

build/musicb.adpcm: tools/make_music.py tools/aica_adpcm.py
	mkdir -p build
	python3 tools/make_music.py --leak --adpcm $@

build/jingleb.adpcm: tools/make_music.py tools/aica_adpcm.py
	mkdir -p build
	python3 tools/make_music.py --leak --jingle $@

dcsplat-cd.elf: src/main.o
	kos-cc -o $@ src/main.o $(LIBS)

disc: dcsplat-cd.elf $(DISC_FILES)
	rm -rf $(DISC_DIR)
	mkdir -p $(DISC_DIR)/scenes
	cp romdisk/*.gsp $(DISC_DIR)/scenes/
	cp $(DISC_FILES) $(DISC_DIR)/
	$(MKDCDISC) -e dcsplat-cd.elf -D $(DISC_DIR) -n DCSPLAT -a MAVERICKUK \
	    -o build/dcsplat.cdi -I -N --allow-overwrite

# ---- Self-contained SD build ----------------------------------------------
# For DreamShell's file manager (no disc emulation): five scenes, both music
# encodings and the textures in a romdisk inside one binary.
SD_DIR = build/sdrom
# The SD build reads its scenes from /dcsplat on the card, so it carries none
# (DreamShell wouldn't launch a 13 MB program with all ten built in). For
# Flycast, which has no SD adapter, build in some: make sd SD_SCENES="00-plush"
SD_SCENES =

dcsplat-sd.elf: src/main.o $(DISC_FILES)
	rm -rf $(SD_DIR) && mkdir -p $(SD_DIR)
	$(foreach s,$(SD_SCENES),cp romdisk/$(s).gsp $(SD_DIR)/;)
	cp $(DISC_FILES) $(SD_DIR)/
	$(KOS_GENROMFS) -f build/sdrom.img -d $(SD_DIR)
	$(KOS_BASE)/utils/bin2c/bin2c build/sdrom.img build/sdrom_tmp.c romdisk
	kos-cc -o build/sdrom_tmp.o -c build/sdrom_tmp.c
	$(KOS_CC) -o build/sdrom.o -r build/sdrom_tmp.o -L$(KOS_BASE)/lib/$(KOS_ARCH) \
	    -L$(KOS_BASE)/addons/lib/$(KOS_ARCH) -L$(KOS_PORTS)/lib -Wl,--whole-archive -lromdiskbase -nostdlib
	kos-cc -o $@ src/main.o build/sdrom.o $(LIBS)

dcsplat-sd.bin: dcsplat-sd.elf
	$(KOS_OBJCOPY) -O binary $< $@

sd: dcsplat-sd.bin

clean: rm-elf
	-rm -f $(OBJS) romdisk.img romdisk_tmp.c romdisk/logo.tex romdisk/music.adpcm romdisk/jingle.adpcm
	-rm -rf build

rm-elf:
	-rm -f $(TARGET)

$(TARGET): $(OBJS)
	kos-cc -o $(TARGET) $(OBJS) $(LIBS)

run: $(TARGET)
	$(FLYCAST) $(CURDIR)/$(TARGET)

.PHONY: all scenes clean rm-elf run disc sd
