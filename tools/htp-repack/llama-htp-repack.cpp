// Repacks a GGUF file (or shard) once into a 4096-byte-aligned Hexagon V79 pre-tiled GGUF.
// Never modifies or deletes the original GGUF. Uses <500 MB RAM by streaming tensor-by-tensor.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using htp_prepacked_nbytes_fn = size_t (*)(const struct ggml_tensor *);
using htp_prepack_tensor_fn   = void   (*)(const struct ggml_tensor *, const void *, size_t, void *, size_t);

static inline uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1) & ~(a - 1);
}

static bool pread_all(int fd, void * dst, size_t n, uint64_t off) {
    uint8_t * p = (uint8_t *) dst;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, (off_t) (off + done));
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

static bool write_all(int fd, const void * src, size_t n) {
    const uint8_t * p = (const uint8_t *) src;
    size_t done = 0;
    while (done < n) {
        ssize_t w = write(fd, p + done, n - done);
        if (w <= 0) return false;
        done += (size_t) w;
    }
    return true;
}

static void append_u32(std::vector<uint8_t> & buf, uint32_t v) {
    const uint8_t * p = (const uint8_t *) &v;
    buf.insert(buf.end(), p, p + sizeof(v));
}
static void append_u64(std::vector<uint8_t> & buf, uint64_t v) {
    const uint8_t * p = (const uint8_t *) &v;
    buf.insert(buf.end(), p, p + sizeof(v));
}
static void append_i64(std::vector<uint8_t> & buf, int64_t v) {
    const uint8_t * p = (const uint8_t *) &v;
    buf.insert(buf.end(), p, p + sizeof(v));
}
static void append_str(std::vector<uint8_t> & buf, const std::string & s) {
    append_u64(buf, (uint64_t) s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}
static size_t gguf_elem_size(gguf_type t) {
    switch (t) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

static void append_kv_val(std::vector<uint8_t> & buf, const gguf_context * ctx, int64_t kid) {
    const gguf_type t = gguf_get_kv_type(ctx, kid);
    append_u32(buf, (uint32_t) t);
    switch (t) {
        case GGUF_TYPE_UINT8:   { uint8_t  v = gguf_get_val_u8(ctx, kid);   buf.push_back(v); break; }
        case GGUF_TYPE_INT8:    { int8_t   v = gguf_get_val_i8(ctx, kid);   buf.push_back((uint8_t) v); break; }
        case GGUF_TYPE_UINT16:  { uint16_t v = gguf_get_val_u16(ctx, kid);  const uint8_t * p = (const uint8_t *) &v; buf.insert(buf.end(), p, p + 2); break; }
        case GGUF_TYPE_INT16:   { int16_t  v = gguf_get_val_i16(ctx, kid);  const uint8_t * p = (const uint8_t *) &v; buf.insert(buf.end(), p, p + 2); break; }
        case GGUF_TYPE_UINT32:  { append_u32(buf, gguf_get_val_u32(ctx, kid)); break; }
        case GGUF_TYPE_INT32:   { int32_t  v = gguf_get_val_i32(ctx, kid);  append_u32(buf, (uint32_t) v); break; }
        case GGUF_TYPE_FLOAT32: { float    v = gguf_get_val_f32(ctx, kid);  const uint8_t * p = (const uint8_t *) &v; buf.insert(buf.end(), p, p + 4); break; }
        case GGUF_TYPE_BOOL:    { uint8_t  v = gguf_get_val_bool(ctx, kid) ? 1 : 0; buf.push_back(v); break; }
        case GGUF_TYPE_STRING:  { append_str(buf, gguf_get_val_str(ctx, kid)); break; }
        case GGUF_TYPE_UINT64:  { append_u64(buf, gguf_get_val_u64(ctx, kid)); break; }
        case GGUF_TYPE_INT64:   { append_i64(buf, gguf_get_val_i64(ctx, kid)); break; }
        case GGUF_TYPE_FLOAT64: { double   v = gguf_get_val_f64(ctx, kid);  const uint8_t * p = (const uint8_t *) &v; buf.insert(buf.end(), p, p + 8); break; }
        case GGUF_TYPE_ARRAY: {
            const gguf_type at = gguf_get_arr_type(ctx, kid);
            const size_t    n  = gguf_get_arr_n(ctx, kid);
            append_u32(buf, (uint32_t) at);
            append_u64(buf, (uint64_t) n);
            if (at == GGUF_TYPE_STRING) {
                for (size_t i = 0; i < n; ++i) {
                    append_str(buf, gguf_get_arr_str(ctx, kid, i));
                }
            } else {
                const size_t esz = gguf_elem_size(at);
                const uint8_t * d = (const uint8_t *) gguf_get_arr_data(ctx, kid);
                buf.insert(buf.end(), d, d + n * esz);
            }
            break;
        }
        default:
            fprintf(stderr, "Unsupported GGUF KV type %d\n", (int) t);
            std::exit(2);
    }
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input.gguf> <output-htp-v79.gguf>\n", argv[0]);
        return 1;
    }
    const std::string in_path  = argv[1];
    const std::string out_path = argv[2];
    if (in_path == out_path) {
        fprintf(stderr, "Error: output path must differ from input path (original GGUF is never overwritten)\n");
        return 1;
    }

    auto t_start = std::chrono::steady_clock::now();

    // Load Hexagon backend plugin to get exact bit-identical repacker functions
    ggml_backend_load_all();
    ggml_backend_reg_t hex_reg = ggml_backend_reg_by_name("HTP");
    if (!hex_reg) {
        fprintf(stderr, "Error: Hexagon backend plugin not found (check LD_LIBRARY_PATH / ADSP_LIBRARY_PATH)\n");
        return 1;
    }
    auto fn_nbytes = (htp_prepacked_nbytes_fn) ggml_backend_reg_get_proc_address(hex_reg, "ggml_hexagon_prepacked_nbytes");
    auto fn_repack = (htp_prepack_tensor_fn)   ggml_backend_reg_get_proc_address(hex_reg, "ggml_hexagon_prepack_tensor");
    if (!fn_nbytes || !fn_repack) {
        fprintf(stderr, "Error: Hexagon backend missing prepack proc addresses\n");
        return 1;
    }

    struct ggml_context * gctx = nullptr;
    struct gguf_init_params gp = { /* no_alloc = */ true, /* ctx = */ &gctx };
    struct gguf_context * ctx = gguf_init_from_file(in_path.c_str(), gp);
    if (!ctx || !gctx) {
        fprintf(stderr, "Error: failed to open input GGUF '%s'\n", in_path.c_str());
        return 1;
    }

    if (gguf_find_key(ctx, "hexagon.tiled_arch") >= 0) {
        fprintf(stderr, "Error: '%s' is already a pre-tiled Hexagon GGUF\n", in_path.c_str());
        gguf_free(ctx); ggml_free(gctx);
        return 1;
    }

    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    const int64_t n_kv_in   = gguf_get_n_kv(ctx);
    const uint64_t ALIGN    = 4096;

    std::vector<ggml_tensor *> tensors((size_t) n_tensors, nullptr);
    std::vector<uint64_t> tiled_nbytes((size_t) n_tensors, 0);
    std::vector<uint64_t> out_offsets((size_t) n_tensors, 0);

    uint64_t cur_off = 0;
    size_t n_repacked = 0;
    uint64_t total_in_bytes = 0, total_out_bytes = 0;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        ggml_tensor * t = ggml_get_tensor(gctx, name);
        if (!t) {
            fprintf(stderr, "Error: missing tensor '%s' in ggml_context\n", name);
            return 1;
        }
        tensors[i] = t;
        const size_t raw_sz = ggml_nbytes(t);
        const size_t t_sz   = fn_nbytes(t);
        tiled_nbytes[i] = (uint64_t) t_sz;
        out_offsets[i]  = cur_off;
        const uint64_t disk_sz = t_sz > 0 ? (uint64_t) t_sz : (uint64_t) raw_sz;
        cur_off += align_up(disk_sz, ALIGN);
        total_in_bytes  += raw_sz;
        total_out_bytes += disk_sz;
        if (t_sz > 0) ++n_repacked;
    }

    printf("Input:  %s (%lld tensors, %zu to pre-tile for Hexagon V79)\n",
           in_path.c_str(), (long long) n_tensors, n_repacked);
    printf("Output: %s (4096-byte aligned for zero-copy O_DIRECT, raw=%.2f GiB -> tiled=%.2f GiB)\n",
           out_path.c_str(), total_in_bytes / 1073741824.0, total_out_bytes / 1073741824.0);

    // Serialize GGUF v3 header with general.alignment=4096, hexagon.tiled_arch="v79", hexagon.tiled_nbytes=[...]
    std::vector<int64_t> keep_kvs;
    for (int64_t k = 0; k < n_kv_in; ++k) {
        const char * kn = gguf_get_key(ctx, k);
        if (strcmp(kn, "general.alignment") == 0 ||
            strcmp(kn, "hexagon.tiled_arch") == 0 ||
            strcmp(kn, "hexagon.tiled_nbytes") == 0) {
            continue;
        }
        keep_kvs.push_back(k);
    }

    std::vector<uint8_t> hdr;
    hdr.reserve(1024 * 1024);
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    append_u32(hdr, 3u); // GGUF v3
    append_u64(hdr, (uint64_t) n_tensors);
    append_u64(hdr, (uint64_t) (keep_kvs.size() + 3)); // + general.alignment, hexagon.tiled_arch, hexagon.tiled_nbytes

    for (int64_t k : keep_kvs) {
        append_str(hdr, gguf_get_key(ctx, k));
        append_kv_val(hdr, ctx, k);
    }
    // general.alignment = 4096
    append_str(hdr, "general.alignment");
    append_u32(hdr, (uint32_t) GGUF_TYPE_UINT32);
    append_u32(hdr, (uint32_t) ALIGN);
    // hexagon.tiled_arch = "v79"
    append_str(hdr, "hexagon.tiled_arch");
    append_u32(hdr, (uint32_t) GGUF_TYPE_STRING);
    append_str(hdr, "v79");
    // hexagon.tiled_nbytes = uint64_t[n_tensors]
    append_str(hdr, "hexagon.tiled_nbytes");
    append_u32(hdr, (uint32_t) GGUF_TYPE_ARRAY);
    append_u32(hdr, (uint32_t) GGUF_TYPE_UINT64);
    append_u64(hdr, (uint64_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        append_u64(hdr, tiled_nbytes[i]);
    }

    // Tensor infos
    for (int64_t i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = tensors[i];
        append_str(hdr, gguf_get_tensor_name(ctx, i));
        uint32_t ndims = 1;
        if (t->ne[3] > 1) ndims = 4;
        else if (t->ne[2] > 1) ndims = 3;
        else if (t->ne[1] > 1) ndims = 2;
        append_u32(hdr, ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            append_u64(hdr, (uint64_t) t->ne[d]);
        }
        append_u32(hdr, (uint32_t) t->type);
        append_u64(hdr, out_offsets[i]);
    }

    const uint64_t hdr_padded = align_up(hdr.size(), ALIGN);
    hdr.resize((size_t) hdr_padded, 0);

    int in_fd = open(in_path.c_str(), O_RDONLY);
    if (in_fd < 0) { perror("open input"); return 1; }
    posix_fadvise(in_fd, 0, 0, POSIX_FADV_SEQUENTIAL);

    const std::string tmp_path = out_path + ".tmp";
    int out_fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) { perror("open output"); close(in_fd); return 1; }

    if (!write_all(out_fd, hdr.data(), hdr.size())) {
        perror("write header");
        close(in_fd); close(out_fd); unlink(tmp_path.c_str());
        return 1;
    }

    const uint64_t in_data_off = (uint64_t) gguf_get_data_offset(ctx);
    std::vector<uint8_t> raw_buf;
    std::vector<uint8_t> tiled_buf;
    std::vector<uint8_t> zeros(ALIGN, 0);

    for (int64_t i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = tensors[i];
        const size_t raw_sz = ggml_nbytes(t);
        const uint64_t in_off = in_data_off + (uint64_t) gguf_get_tensor_offset(ctx, i);

        if (tiled_nbytes[i] > 0) {
            raw_buf.resize(raw_sz);
            tiled_buf.resize((size_t) tiled_nbytes[i]);
            if (!pread_all(in_fd, raw_buf.data(), raw_sz, in_off)) {
                fprintf(stderr, "Error reading tensor '%s'\n", t->name);
                close(in_fd); close(out_fd); unlink(tmp_path.c_str());
                return 1;
            }
            fn_repack(t, raw_buf.data(), raw_sz, tiled_buf.data(), tiled_buf.size());
            if (!write_all(out_fd, tiled_buf.data(), tiled_buf.size())) {
                perror("write tiled tensor");
                close(in_fd); close(out_fd); unlink(tmp_path.c_str());
                return 1;
            }
            const size_t pad = (size_t) (align_up(tiled_buf.size(), ALIGN) - tiled_buf.size());
            if (pad > 0 && !write_all(out_fd, zeros.data(), pad)) {
                perror("write pad");
                close(in_fd); close(out_fd); unlink(tmp_path.c_str());
                return 1;
            }
        } else {
            // Stream raw tensor (in <=64 MiB chunks so huge PLE tensors like 11.8 GB use tiny RAM!)
            const size_t CHUNK = 64 * 1024 * 1024;
            raw_buf.resize(std::min<size_t>(raw_sz, CHUNK));
            size_t done = 0;
            while (done < raw_sz) {
                const size_t n = std::min<size_t>(raw_sz - done, CHUNK);
                if (!pread_all(in_fd, raw_buf.data(), n, in_off + done) || !write_all(out_fd, raw_buf.data(), n)) {
                    fprintf(stderr, "Error copying raw tensor '%s'\n", t->name);
                    close(in_fd); close(out_fd); unlink(tmp_path.c_str());
                    return 1;
                }
                done += n;
            }
            const size_t pad = (size_t) (align_up(raw_sz, ALIGN) - raw_sz);
            if (pad > 0 && !write_all(out_fd, zeros.data(), pad)) {
                perror("write pad");
                close(in_fd); close(out_fd); unlink(tmp_path.c_str());
                return 1;
            }
        }
        // Drop input & output page cache periodically so we never pressure RAM
        posix_fadvise(in_fd, (off_t) in_off, (off_t) raw_sz, POSIX_FADV_DONTNEED);
        if ((i + 1) % 100 == 0 || i + 1 == n_tensors) {
            printf("  [%lld / %lld] tensors processed...\n", (long long) (i + 1), (long long) n_tensors);
            fflush(stdout);
        }
    }

    fsync(out_fd);
    close(out_fd);
    close(in_fd);
    if (rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        perror("rename");
        unlink(tmp_path.c_str());
        return 1;
    }

    gguf_free(ctx);
    ggml_free(gctx);

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    printf("Done in %.2f s -> %s\n", secs, out_path.c_str());
    return 0;
}
