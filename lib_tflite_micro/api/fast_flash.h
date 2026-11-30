#pragma once

/**
 * fast_flash: calibrated, high-speed reads of the weights image from QSPI flash.
 *
 * Backends (one per architecture, same API):
 *   XS3  src/flash/fast_flash_xs3.c   libquadflash + bit-banged read loop
 *   VX4  src/flash/fast_flash_vx4.c   libflash / libflashdata boost reads
 *
 * Usage:
 *   fast_flash_ports_t ports  = { CS, SCLK, SIO, CLKBLK };
 *   fast_flash_spec_t  spec[] = { FAST_FLASH_SPEC_DEFAULT };
 *   fast_flash_connect(&ports, spec, 1);
 *   fast_flash_init(&ports);
 *   fast_flash_read(&ports, addr, word_count, buf, 0);
 *
 * The weights image (xformer's generate_flash(), layout in
 * src/flash/flash_image.h) starts with a 32-byte training pattern, used to
 * calibrate the read timing. Like everything in the image it is
 * nibble-reversed before being written to flash, and read back un-reversed:
 *
 *   0xff, 0x00, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f,
 *   0xff, 0x00, 0xff, 0x00, 0xff, 0x00, 0xff, 0x00,
 *   0x31, 0xf7, 0xce, 0x08, 0x31, 0xf7, 0xce, 0x08,
 *   0x9c, 0x63, 0x9c, 0x63, 0x9c, 0x63, 0x9c, 0x63
 */

#include "api.h"               // C_API_START/END, chanend_t, __VX4B__

/* ------------------------------------------------------------------------- */
/* Constants                                                                 */
/* ------------------------------------------------------------------------- */

#define FAST_FLASH_ERROR_NO_IMAGE  (-100)  ///< fast_flash_init(): no weights image found

/* ------------------------------------------------------------------------- */
/* Types: generic names over the tools' flash types                          */
/* ------------------------------------------------------------------------- */

#if defined(__XS3A__)

#include <quadflash.h>         // fl_QSPIPorts, fl_QuadDeviceSpec (libquadflash)
#include <QuadSpecMacros.h>    // FL_QUADDEVICE_DEFAULT

#define FAST_FLASH_SPEC_DEFAULT  FL_QUADDEVICE_DEFAULT

typedef fl_QSPIPorts      fast_flash_ports_t;
typedef fl_QuadDeviceSpec fast_flash_spec_t;

#elif defined(__VX4B__)

#include <xmos_flash.h>        // flash_ports_t (libflash)

typedef flash_ports_t fast_flash_ports_t;
typedef struct {
  unsigned num_pages;      ///< Number of 256-byte pages; 0 = discover via SFDP.
  unsigned core_clock_hz;  ///< xcore clock frequency.
  unsigned flash_sclk_hz;  ///< Maximum QSPI SCLK for the board/device.
} fast_flash_spec_t;

#define FAST_FLASH_SPEC_DEFAULT  { 0, 600000000, 50000000 }

#else
#error "fast_flash: unsupported architecture (needs __XS3A__ or __VX4B__)"
#endif

/* ------------------------------------------------------------------------- */
/* API                                                                       */
/* ------------------------------------------------------------------------- */

C_API_START

/** Connect to the flash device.
 *
 * \param ports   QSPI ports and clock block connected to the flash
 * \param spec    candidate device descriptions (VX4 uses spec[0] only)
 * \param n_spec  number of entries in spec
 * \returns       0, or a negative value on failure
 */
int fast_flash_connect(
  fast_flash_ports_t *ports,
  const fast_flash_spec_t spec[],
  unsigned n_spec);

/** Find the weights image and calibrate the read timing.
 *
 * The image is looked for at the data partition base reported by the tools,
 * then at address 0 (where "xflash --data" puts it without a boot partition).
 *
 * \param ports  as given to fast_flash_connect()
 * \returns      0 if successful
 *               -1..-5 if the timing window is too small (size 0..4)
 *               FAST_FLASH_ERROR_NO_IMAGE if no weights image is found
 */
int fast_flash_init(fast_flash_ports_t *ports);

/** Read words from the weights image.
 *
 * \param ports       as given to fast_flash_connect()
 * \param addr        byte address in the weights image
 * \param word_count  number of words to read
 * \param read_data   destination (unused if c_data_out is set)
 * \param c_data_out  channel end to output the data on instead, or 0
 */
void fast_flash_read(
  fast_flash_ports_t *ports,
  unsigned addr,
  unsigned word_count,
  unsigned read_data[],
  chanend_t c_data_out);

C_API_END
