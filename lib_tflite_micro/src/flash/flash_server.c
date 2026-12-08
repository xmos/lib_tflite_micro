// Weights server over QSPI flash; architecture-independent.
// The flash access backend is fast_flash_xs3.c or fast_flash_vx4.c (see fast_flash.h).

#include <stddef.h>
#include <stdint.h>
#include <xcore/channel.h>
#include <xcore/select.h>
#include <xcore/assert.h>
#include "flash_server.h"

#include "fast_flash.h"
#include "flash_image.h"


// Returns 0 if the image version matches what this server understands.
static int flash_version_check(fast_flash_ports_t *qspi) {
    unsigned version;
    fast_flash_read(qspi, FLASH_IMAGE_VERSION_OFFSET, 1, &version, 0);
    return (version == WEIGHTS_IMAGE_VERSION) ? 0 : -1;
}



static int flash_server_operate(chanend_t c_flash, weights_header_t *headers, fast_flash_ports_t *qspi) {
    int address, bytes;
    weights_server_cmd_t cmd;
    cmd = chan_in_word(c_flash);
    if (cmd == WEIGHTS_READ_PARAMETERS) {
        // Set not parallel mode
        chan_out_word(c_flash, 0);
        address = chan_in_word(c_flash);
        bytes   = chan_in_word(c_flash);
        address = headers->parameters_start + address;
        fast_flash_read(qspi, address, bytes/4, NULL, c_flash);
    } else if (cmd == WEIGHTS_READ_PARAMETERS_ASYNC) {
        int N;
        int target_address[WEIGHTS_SERVER_MAX_BLOCKS];
        int size_in_bytes[WEIGHTS_SERVER_MAX_BLOCKS];
        address = chan_in_word(c_flash);
        N       = chan_in_word(c_flash);
        xassert(N >= 0 && N <= WEIGHTS_SERVER_MAX_BLOCKS);
        for(int i = 0; i < N; i++) {
            size_in_bytes[i] = chan_in_word(c_flash);
            target_address[i] = chan_in_word(c_flash);
        }
        address = headers->parameters_start + address;
        for(int i = 0; i < N; i++) {
            // No channel end: the data goes straight to target_address.
            fast_flash_read(qspi,
                            address,
                            size_in_bytes[i] / 4,
                            (unsigned *)target_address[i],
                            0);
            address += size_in_bytes[i];
        }
        chanend_out_end_token(c_flash);
    } else if (cmd == WEIGHTS_SERVER_INIT) {
        ; // TODO
    } else if (cmd == WEIGHTS_SERVER_QUIT) {
        return 0;
    } else {
        xassert(0 && "flash_server: unknown command");
    }
    return 1;
}


void flash_server(chanend_t c_flash[], weights_header_t headers[], int n_flash,
                  fast_flash_ports_t *qspi, fast_flash_spec_t flash_spec[],
                  int n_flash_spec) {
    xassert(n_flash >= 1 && n_flash <= FLASH_SERVER_MAX_CLIENTS);

    int res;
    res = fast_flash_connect(qspi, flash_spec, n_flash_spec);
    xassert(res == 0);
    res = fast_flash_init(qspi);
    xassert(res == 0);
    res = flash_version_check(qspi);
    xassert(res == 0);
    (void)res;  // only read by xassert, which NDEBUG removes
    
    // Read the client headers into the caller's array.
    unsigned header_words = n_flash * sizeof(weights_header_t) / 4;
    fast_flash_read(qspi,
                    FLASH_IMAGE_HEADERS_OFFSET,
                    header_words,
                    (unsigned *)headers,
                    0);
    
    if (n_flash == 1) {
        while(flash_server_operate(c_flash[0], &headers[0], qspi)) {
            ;
        }
    } else if (n_flash == 2) {  // This is a bit unpleasant
        SELECT_RES(
            CASE_THEN(c_flash[0], channel0),
            CASE_THEN(c_flash[1], channel1)
            )
        {
        channel0:
            if (flash_server_operate(c_flash[0], &headers[0], qspi)) {
                SELECT_CONTINUE_NO_RESET;
            } else {
                break;
            }
        channel1:
            if (flash_server_operate(c_flash[1], &headers[1], qspi)) {
                SELECT_CONTINUE_NO_RESET;
            } else {
                break;
            }
        }
    }
}

