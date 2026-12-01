#pragma once

/**
 * flash_server: a weights server (see weights_server.h) that serves model
 * parameters from QSPI flash, using fast_flash for the reads.
 *
 * Usage (C, C++ and XC):
 *   fast_flash_ports_t ports  = { CS, SCLK, SIO, CLKBLK };
 *   fast_flash_spec_t  spec[] = { FAST_FLASH_SPEC_DEFAULT };
 *   flash_t            headers[N_CLIENTS];
 *   flash_server(c_clients, headers, N_CLIENTS, &ports, spec, 1);
 *
 * A client stops the server with chan_out_word(c, FLASH_SERVER_QUIT)
 * (XC: c <: FLASH_SERVER_QUIT).
 */

#include "api.h"               // C_API_START/END, chanend_t
#include "fast_flash.h"        // fast_flash_ports_t, fast_flash_spec_t
#include "weights_server.h"    // weights_server_header_t, WEIGHTS_* commands

/* ------------------------------------------------------------------------- */
/* Constants                                                                 */
/* ------------------------------------------------------------------------- */

/** Maximum number of clients one flash server can serve. */
#define FLASH_SERVER_MAX_CLIENTS  2

/** Flash names for the weights-server protocol, used by applications. */
#define FLASH_SERVER_INIT  WEIGHTS_SERVER_INIT
#define FLASH_SERVER_QUIT  WEIGHTS_SERVER_QUIT

/* ------------------------------------------------------------------------- */
/* Types                                                                     */
/* ------------------------------------------------------------------------- */

/** Per-client header, read from the flash image by the server. */
typedef weights_server_header_t flash_t;

/* ------------------------------------------------------------------------- */
/* API                                                                       */
/* ------------------------------------------------------------------------- */

/** Run a flash server. Connects to the flash, finds and checks the weights
 * image, reads the client headers, then serves client requests until a
 * client sends FLASH_SERVER_QUIT.
 *
 * There is one flash server per flash device; its clients can be on any tile.
 *
 * \param c_flash_clients  channel ends, one per client
 * \param headers          space for one header per client, filled from flash
 * \param n_flash_clients  number of clients, 1..FLASH_SERVER_MAX_CLIENTS
 * \param qspi             QSPI ports and clock block connected to the flash
 * \param flash_spec       candidate flash device descriptions
 * \param n_flash_spec     number of entries in flash_spec
 */
C_API_START

void flash_server(
  chanend_t c_flash_clients[],
  flash_t headers[],
  int n_flash_clients,
  fast_flash_ports_t *qspi,
  fast_flash_spec_t flash_spec[],
  int n_flash_spec);

C_API_END
