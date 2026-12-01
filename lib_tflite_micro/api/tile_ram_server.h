#pragma once

/**
 * tile_ram_server: a weights server (see weights_server.h) that serves model
 * parameters from an array in this tile's RAM to a model on another tile.
 *
 * Usage (C, C++ and XC):
 *   extern const int8_t weights[];   // xformer's tile RAM image
 *   tile_ram_header_t   headers[1];
 *   tile_ram_server(c_clients, headers, 1, weights);
 *
 * A client stops the server with chan_out_word(c, WEIGHTS_SERVER_QUIT)
 * (XC: c <: WEIGHTS_SERVER_QUIT).
 */

#include <stdint.h>
#include "api.h"               // C_API_START/END, chanend_t
#include "weights_server.h"    // weights_server_header_t, WEIGHTS_* commands

/* ------------------------------------------------------------------------- */
/* Constants                                                                 */
/* ------------------------------------------------------------------------- */

/** Maximum number of clients one tile RAM server can serve. */
#define TILE_RAM_SERVER_MAX_CLIENTS  1

/* ------------------------------------------------------------------------- */
/* Types                                                                     */
/* ------------------------------------------------------------------------- */

/** Per-client header, read from the tile RAM image by the server. */
typedef weights_server_header_t tile_ram_header_t;

/* ------------------------------------------------------------------------- */
/* API                                                                       */
/* ------------------------------------------------------------------------- */

C_API_START

/** Run a tile RAM server. Checks the image version, reads the client headers,
 * then serves client requests until the client sends WEIGHTS_SERVER_QUIT.
 *
 * Reads are sent with the parallel transport, so the client's model must be
 * compiled with at least four threads (XS3 only).
 *
 * \param c_tile_ram_clients  channel ends, one per client
 * \param headers             space for one header per client, filled from data
 * \param n_tile_ram_clients  number of clients, 1..TILE_RAM_SERVER_MAX_CLIENTS
 * \param data                tile RAM image (xformer output)
 */
void tile_ram_server(
  chanend_t c_tile_ram_clients[],
  tile_ram_header_t headers[],
  int n_tile_ram_clients,
  const int8_t data[]);

C_API_END
