#include <stddef.h>
#include <stdint.h>

int64_t bt_host_file_size(const uint8_t *file, size_t len) {
    (void)file;
    (void)len;
    return -1;
}

int32_t bt_host_file_read(const uint8_t *file, size_t file_len, uint64_t at, uint8_t *dst, size_t dst_len) {
    (void)file;
    (void)file_len;
    (void)at;
    (void)dst;
    (void)dst_len;
    return -1;
}

double bt_host_now_ms(void) {
    return 0.0;
}
