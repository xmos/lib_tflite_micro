// VX4 flash backend: implements fast_flash_connect / fast_flash_init /
// fast_flash_read (see fast_flash.h) on top of the tools' libflash
// (xmos_flash.h) and libflashdata (xmos_flashdata.h).
// Link with: -lflash -lflashdata
#include "fast_flash.h"
#include "flash_image.h"

#if defined(__VX4B__)

#include <stdbool.h>
#include <xcore/chanend.h>
#include <xcore/channel_streaming.h>
#include <xmos_flash.h>
#include <xmos_flashdata.h>

#define READ_CHUNK_WORDS       64

// SCLK for plain reads while connecting (SFDP, partition table, finding the
// image): libflash's documented limit for quad reads.
#define PLAIN_READ_SCLK_HZ     50000000

// Boost read clocks to try, fastest first; the first one that calibrates is
// used. With a 600 MHz core they are exact.
static const unsigned BOOST_SCLK_HZ[] = {
    100000000,  // core / 6
     75000000,  // core / 8
     60000000,  // core / 10
     50000000,  // core / 12
};
static const unsigned N_BOOST_SCLK = sizeof(BOOST_SCLK_HZ) / sizeof(BOOST_SCLK_HZ[0]);

// Note: unlike the XS3 bit-banged reader, libflash's boost reads already return
// the FlashBuilder image in the right byte/nibble order (plain reads don't).

static flash_ports_t       g_ports;   // must be a global (libflash requirement)
static flash_handle_t      g_flash;
static flashdata_handle_t  g_flashdata;
static flashboost_handle_t g_boost;
static fast_flash_spec_t   g_spec;
static unsigned            g_data_offset;
static unsigned            g_device_bytes;
static int                 g_reported_base;   // from the partition table, or -1
static int                 g_boost_active;

// Swap the two nibbles of every byte in w.
static unsigned swap_nibbles(unsigned w) {
    return ((w & 0x0f0f0f0fu) << 4) | ((w >> 4) & 0x0f0f0f0fu);
}

// True if the weights image starts at flash address base (plain read; image is nibble-swapped).
static bool is_weights_image_at(int base) {
    unsigned w;
    if (base < 0 || (unsigned)base + FLASH_IMAGE_VERSION_OFFSET + 4 > g_device_bytes) return false;
    flash_read_quad(&g_flash, (unsigned)base + FLASH_IMAGE_VERSION_OFFSET, &w, 1);
    return swap_nibbles(w) == WEIGHTS_IMAGE_VERSION;
}

// Calibrate at sclk_hz and enter boost mode, using the pattern at pattern_address.
static bool start_boost(unsigned pattern_address, unsigned pattern_version, unsigned sclk_hz) {
    flash_clock_setup_t setup = {sclk_hz, g_spec.core_clock_hz, g_spec.reference_clock_hz};
    flashboost_clock_config_t boost_config;
    int res = flashboost_clock_make_config(&boost_config,
                                           &g_flash,
                                           &setup,
                                           pattern_address,
                                           pattern_version,
                                           true);  // flash_high_drive
    if (res != flashboost_success) {
        return false;
    }
    res = flashboost_start(&g_boost, &g_flash, &boost_config);
    if (res != flashboost_success) {
        return false;
    }
    g_boost_active = 1;
    return true;
}

// Connect to the flash, get its size (SFDP) and read the partition table.
int fast_flash_connect(fast_flash_ports_t *qspi, const fast_flash_spec_t spec[], unsigned n_spec) {
    if (n_spec < 1) return FAST_FLASH_ERROR_BAD_SPEC;
    g_spec = spec[0];

    g_ports = *qspi;
    g_ports.flash_mosi    = 0;   // QSPI only
    g_ports.flash_miso    = 0;

    flash_clock_setup_t setup = {PLAIN_READ_SCLK_HZ, g_spec.core_clock_hz, g_spec.reference_clock_hz};
    flash_clock_config_t clock_config;
    if (flash_clock_make_config(&clock_config, &setup) != 0) return FAST_FLASH_ERROR_CLOCK_CONFIG;
    flash_connect(&g_flash, &g_ports, clock_config);

    unsigned num_pages = flash_discover_num_pages(&g_flash);
    if (num_pages == 0) return FAST_FLASH_ERROR_NO_DEVICE;
    g_device_bytes = num_pages * 256;

    // The partition table only exists if a program image was flashed;
    // fast_flash_init() checks the result and falls back to 0.
    g_reported_base = -1;
    if (flashdata_mount(&g_flashdata, &g_flash, num_pages) == flashdata_result_success) {
        g_reported_base = flashptn_data_address(&g_flashdata);
    }
    return FAST_FLASH_OK;
}

// Find the weights image and calibrate boost reads at the fastest clock that works.
int fast_flash_init(fast_flash_ports_t *qspi) {
    (void)qspi;
    if (is_weights_image_at(g_reported_base)) {
        g_data_offset = (unsigned)g_reported_base;
    } else if (is_weights_image_at(0)) {
        g_data_offset = 0;
    } else {
        return FAST_FLASH_ERROR_NO_IMAGE;
    }

    // Calibrate boost at the fastest clock that works, against the bootloader's
    // pattern (if the partition table is valid), else the image's own pattern.
    int bootloader_address = -1, bootloader_version = -1;
    if (g_data_offset == (unsigned)g_reported_base) {
        bootloader_address = flashdata_boost_address(&g_flashdata);
        bootloader_version = flashdata_boost_version(&g_flashdata);
    }
    g_boost_active = 0;
    for (unsigned i = 0; i < N_BOOST_SCLK && !g_boost_active; i++) {
        if (bootloader_address >= 0 && bootloader_version >= 0) {
            start_boost((unsigned)bootloader_address, (unsigned)bootloader_version, BOOST_SCLK_HZ[i]);
        }
        if (!g_boost_active) {
            start_boost(g_data_offset, 1, BOOST_SCLK_HZ[i]);
        }
    }
    return g_boost_active ? FAST_FLASH_OK : FAST_FLASH_ERROR_TIMING_WINDOW;
}

// Read word_count words at image offset addr, into read_data or streamed to c_data_out.
void fast_flash_read(
    fast_flash_ports_t *qspi,
    unsigned addr,
    unsigned word_count,
    unsigned read_data[],
    chanend_t c_data_out)
{
    (void)qspi;
    unsigned byte_address = g_data_offset + addr;

    // Boost reads only: fast_flash_init() failed (and the server stopped) if boost isn't active.
    if (!c_data_out) {
        flash_read_boost(&g_boost, byte_address, read_data, word_count);
        return;
    }

    // Stream to the client exactly like the XS3 reader: word_count words
    // with no handshake, then an END token (see load_weights_synchronous).
    unsigned buf[READ_CHUNK_WORDS];
    while (word_count) {
        unsigned n = word_count < READ_CHUNK_WORDS ? word_count : READ_CHUNK_WORDS;
        flash_read_boost(&g_boost, byte_address, buf, n);
        s_chan_out_buf_word(c_data_out, (const uint32_t *)buf, n);  // no handshake
        byte_address += 4 * n;
        word_count   -= n;
    }
    chanend_out_end_token(c_data_out);
}

#endif // defined(__VX4B__)
