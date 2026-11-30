#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <platform.h>
#include <xcore/channel.h>
#include <xcore/chanend.h>
#include "tile_ram_server.h"
#include "memory_parallel_transport.h"

#if defined(__xcore__) 
#include <print.h>
#else
#define printstr(...) printf(__VA_ARGS__)
#endif

#define TMP_BUF_SIZE_IN_BYTES  1024

void tile_ram_server(chanend_t *c_tile_ram, tile_ram_header_t *headers, int n_tile_ram,
                     const int8_t *tile_ram) {
    #ifdef __XS3A__
    uint32_t tmp = ((uint32_t*)tile_ram)[0];
    if ((tmp ^ WEIGHTS_IMAGE_VERSION) != 0) {
        printstr("version check error");
        asm("clre; waiteu");
    }
    memcpy(headers, tile_ram + 4, (n_tile_ram * sizeof(tile_ram_header_t)));
    assert(n_tile_ram == 1);
    int tile_ram_server_alive = 1;
    while(tile_ram_server_alive) {
        int byte_address, number_bytes;
        weights_server_cmd_t cmd;
        int i = 0;           // TODO: extend SELECT-FOR-LOOP
        cmd = chan_in_word(c_tile_ram[i]);
        if (cmd == WEIGHTS_READ_PARAMETERS) {
            // Set parallel mode
            chan_out_word(c_tile_ram[i], 1);
            byte_address = chan_in_word(c_tile_ram[i]);
            number_bytes   = chan_in_word(c_tile_ram[i]);
            byte_address = headers[i].parameters_start + byte_address;
        } else if (cmd == WEIGHTS_SERVER_INIT) {
            ;  // NO init required
        } else if (cmd == WEIGHTS_SERVER_QUIT) {
            tile_ram_server_alive = 0;
        }
        if (tile_ram_server_alive && cmd != WEIGHTS_SERVER_INIT) {
            memory_parallel_send(c_tile_ram[i], &((uint8_t *)tile_ram)[byte_address], number_bytes);
        }
    }
    #elif defined(__VX4B__)
    assert(0 && "Tile Ram server not supported on VX4A!");
    #endif
}
