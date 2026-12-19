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

# The ambient music loop: composed by tools/make_music.py (about a minute),
# then converted to headerless AICA 4-bit ADPCM, left channel then right.
romdisk/music.adpcm: tools/make_music.py
	mkdir -p build
	python3 tools/make_music.py build/music.wav
	$(KOS_BASE)/utils/wav2adpcm/wav2adpcm -n -t build/music.wav $@

romdisk.img: romdisk/music.adpcm

clean: rm-elf
	-rm -f $(OBJS) romdisk.img romdisk_tmp.c romdisk/logo.tex romdisk/music.adpcm
	-rm -rf build

rm-elf:
	-rm -f $(TARGET)

$(TARGET): $(OBJS)
	kos-cc -o $(TARGET) $(OBJS)

run: $(TARGET)
	$(FLYCAST) $(CURDIR)/$(TARGET)

.PHONY: all scenes clean rm-elf run
