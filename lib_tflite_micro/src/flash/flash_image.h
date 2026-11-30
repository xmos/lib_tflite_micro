#pragma once

/**
 * Layout of the weights image in flash (xformer's generate_flash()).
 * Private to src/flash.
 *
 *   offset  0  32-byte training pattern (see fast_flash.h)
 *   offset 32  version word (WEIGHTS_IMAGE_VERSION)
 *   offset 36  weights-server headers, one per client, then the data
 */

#include "weights_server.h"    // WEIGHTS_IMAGE_VERSION

#define FLASH_IMAGE_VERSION_OFFSET  32
#define FLASH_IMAGE_HEADERS_OFFSET  36
