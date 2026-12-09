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

/** Return values of fast_flash_connect() and fast_flash_init(). */
typedef enum {
  FAST_FLASH_OK                  =  0,  ///< Success.
  FAST_FLASH_ERROR_BAD_SPEC      = -1,  ///< connect: no device spec given.
  FAST_FLASH_ERROR_CLOCK_CONFIG  = -2,  ///< connect: requested clocks cannot be configured.
  FAST_FLASH_ERROR_NO_DEVICE     = -3,  ///< connect: flash device not found.
  FAST_FLASH_ERROR_NO_IMAGE      = -4,  ///< init: no weights image found.
  FAST_FLASH_ERROR_TIMING_WINDOW = -5,  ///< init: read timing window too small.
} fast_flash_error_t;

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
  unsigned boost_sclk_hz;  ///< QSPI SCLK for boost reads; 0 = flash_sclk_hz.
} fast_flash_spec_t;

/* Defaults for XK-EVK-XU416. Override with -D if the app's XN file differs. */

/** xcore clock: XN SystemFrequency. */
#ifndef FAST_FLASH_CORE_CLOCK_HZ
#define FAST_FLASH_CORE_CLOCK_HZ       600000000
#endif

/** Reference clock: XN ReferenceFrequency. */
#ifndef FAST_FLASH_REFERENCE_CLOCK_HZ
#define FAST_FLASH_REFERENCE_CLOCK_HZ  100000000
#endif

/** Maximum QSPI SCLK: libflash's documented limit for quad reads. */
#ifndef FAST_FLASH_SCLK_HZ
#define FAST_FLASH_SCLK_HZ             50000000
#endif

/** QSPI SCLK for boost reads (the weights), via FAST_FLASH_SPEC_DEFAULT.
 * Boost reads are calibrated against the image's timing pattern, and fall
 * back to plain reads at FAST_FLASH_SCLK_HZ if no reliable setting is found.
 * Define it when building the app (e.g. -DFAST_FLASH_BOOST_SCLK_HZ=100000000). */
#ifndef FAST_FLASH_BOOST_SCLK_HZ
#define FAST_FLASH_BOOST_SCLK_HZ       FAST_FLASH_SCLK_HZ
#endif

#define FAST_FLASH_SPEC_DEFAULT  {                  \
    .num_pages     = 0,                             \
    .core_clock_hz = FAST_FLASH_CORE_CLOCK_HZ,      \
    .flash_sclk_hz = FAST_FLASH_SCLK_HZ,            \
    .boost_sclk_hz = FAST_FLASH_BOOST_SCLK_HZ,      \
  }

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
 * \returns       FAST_FLASH_OK, or a negative fast_flash_error_t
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
 * \returns      FAST_FLASH_OK, FAST_FLASH_ERROR_NO_IMAGE or
 *               FAST_FLASH_ERROR_TIMING_WINDOW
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
