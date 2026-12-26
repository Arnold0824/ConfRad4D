#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int MAX_K_DZ = 16;
constexpr int HIST_BINS = 57;
constexpr int SUB_BANDS = 3;
constexpr int SUB_ACC = 7;   // [wsum, rcs, vrc, tm, abs_ul, abs_uw, dz_rel_norm]
constexpr int BOX_ACC = 5;   // [w_box_sum, w_box_dz, w_box_dz2, in_strict, in_halo]

// Float atomicMin / atomicMax via bit-cast CAS loop (safe for IEEE-754 signed floats;
// NaN inputs fail the while comparison and are skipped without modifying memory).
__device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
    unsigned int* uaddr = reinterpret_cast<unsigned int*>(addr);
    unsigned int old = *uaddr, assumed;
    while (val < __uint_as_float(old)) {
        assumed = old;
        old = atomicCAS(uaddr, assumed, __float_as_uint(val));
        if (assumed == old) break;
    }
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    unsigned int* uaddr = reinterpret_cast<unsigned int*>(addr);
    unsigned int old = *uaddr, assumed;
    while (val > __uint_as_float(old)) {
        assumed = old;
        old = atomicCAS(uaddr, assumed, __float_as_uint(val));
        if (assumed == old) break;
    }
}

// Single-pass fused CUDA kernel: one threadblock per (b, m) proposal.
// Shared memory stores 57-bin quantile histogram + K_dz x 3 sub-bands + box stats (~1.5 KB).
// Zero [B, M, N] HBM allocation, zero scatter_add_/cumsum launches!
template <int BLOCK_THREADS>
__global__ void ug_vernier_radar_features_kernel(
    const float* __restrict__ proposals,  // [B, M, 7]
    const float* __restrict__ raw_points, // [B, N, C_pt]
    const uint8_t* __restrict__ pt_mask,  // [B, N]
    const float* __restrict__ dz_grid,    // [K_dz]
    float* __restrict__ rad_hyp,          // [B, M, K_dz, 32]
    float* __restrict__ rad_col,          // [B, M, 10]
    int B,
    int M,
    int N,
    int C_pt,
    int K_dz
) {
    const int bm = blockIdx.x;
    if (bm >= B * M) return;
    const int b = bm / M;
    const int tid = threadIdx.x;

    __shared__ float s_hist[HIST_BINS];
    __shared__ double s_col_cnt;
    __shared__ double s_col_dz;
    __shared__ double s_col_dz2;
    __shared__ float s_col_min;
    __shared__ float s_col_max;
    __shared__ float s_dz[MAX_K_DZ];
    __shared__ double s_box_w[MAX_K_DZ][3];   // [w_box_sum, w_box_dz, w_box_dz2] in fp64 -> zero std cancellation!
    __shared__ float s_box_cnt[MAX_K_DZ][2];  // [in_strict, in_halo]
    __shared__ float s_sub[MAX_K_DZ][SUB_BANDS][SUB_ACC];

    for (int i = tid; i < HIST_BINS; i += BLOCK_THREADS) s_hist[i] = 0.0f;
    if (tid == 0) {
        s_col_cnt = 0.0;
        s_col_dz = 0.0;
        s_col_dz2 = 0.0;
        s_col_min = 1e3f;
        s_col_max = -1e3f;
    }
    for (int k = tid; k < K_dz; k += BLOCK_THREADS) {
        s_dz[k] = dz_grid[k];
        s_box_w[k][0] = 0.0;
        s_box_w[k][1] = 0.0;
        s_box_w[k][2] = 0.0;
        s_box_cnt[k][0] = 0.0f;
        s_box_cnt[k][1] = 0.0f;
    }
    const int total_sub = K_dz * SUB_BANDS * SUB_ACC;
    float* s_sub_flat = &s_sub[0][0][0];
    for (int i = tid; i < total_sub; i += BLOCK_THREADS) s_sub_flat[i] = 0.0f;
    __syncthreads();

    const float* p = proposals + bm * 7;
    const float cx = p[0];
    const float cy = p[1];
    const float cz = p[2];
    const float pl = fmaxf(p[3], 0.3f);
    const float pw = fmaxf(p[4], 0.3f);
    const float ph = fmaxf(p[5], 0.3f);
    const float yaw = p[6];
    const float cyaw = cosf(yaw);
    const float syaw = sinf(yaw);
    const float inv_hl = 1.0f / (0.5f * pl + 0.15f);
    const float inv_hw = 1.0f / (0.5f * pw + 0.15f);
    const float half_h = 0.5f * ph;
    const float inv_half_h = 1.0f / half_h;
    const float band_sigma = fmaxf(0.28f * ph, 0.22f);
    const float inv_2sb2 = 0.5f / (band_sigma * band_sigma);
    const float box_sigma = fmaxf(0.52f * ph, 0.35f);
    const float inv_2box2 = 0.5f / (box_sigma * box_sigma);
    const float in_k_cut = 0.65f * ph + 0.25f;
    const float sub_cut = 0.75f * ph + 0.30f;
    const float strict_cut = half_h;
    const float halo_cut = half_h + 0.60f;
    const float sc_vals[SUB_BANDS] = {-0.33f * ph, 0.0f, 0.33f * ph};

    const float* pts_b = raw_points + static_cast<size_t>(b) * N * C_pt;
    const uint8_t* mask_b = pt_mask + static_cast<size_t>(b) * N;

    float local_min = 1e3f;
    float local_max = -1e3f;
    double local_cnt = 0.0;
    double local_dz = 0.0;
    double local_dz2 = 0.0;

    for (int j = tid; j < N; j += BLOCK_THREADS) {
        if (mask_b[j] == 0) continue;
        const float* pt = pts_b + j * C_pt;
        const float dx = pt[0] - cx;
        const float dy = pt[1] - cy;
        const float lx = cyaw * dx + syaw * dy;
        const float ul = lx * inv_hl;
        const float a_ul = fabsf(ul);
        if (a_ul > 1.35f) continue;

        const float ly = -syaw * dx + cyaw * dy;
        const float uw = ly * inv_hw;
        const float a_uw = fabsf(uw);
        if (a_uw > 1.35f) continue;

        const float dz0 = pt[2] - cz;
        const bool in_tight = (a_ul <= 1.05f) && (a_uw <= 1.05f);
        const float w_xy = expf(-0.5f * (ul * ul * 1.2f + uw * uw * 1.2f));
        const float rcs = pt[3] * 0.05f;
        const float vrc = (C_pt >= 6 ? pt[5] : pt[4]) * 0.1f;
        const float tm = (C_pt >= 7 ? pt[6] * 2.0f : 0.0f);
        const float abs_ul_c = fminf(a_ul, 2.0f);
        const float abs_uw_c = fminf(a_uw, 2.0f);

        if (in_tight && fabsf(dz0) <= 2.8f) {
            local_cnt += 1.0;
            local_dz += static_cast<double>(dz0);
            local_dz2 += static_cast<double>(dz0) * static_cast<double>(dz0);
            if (dz0 < local_min) local_min = dz0;
            if (dz0 > local_max) local_max = dz0;
            float qf = rintf((dz0 + 2.8f) * (56.0f / 5.6f));
            int q_idx = static_cast<int>(fminf(fmaxf(qf, 0.0f), 56.0f));
            atomicAdd(&s_hist[q_idx], 1.0f);
        }

        for (int k = 0; k < K_dz; ++k) {
            const float dz_rel = dz0 - s_dz[k];
            const float a_dz = fabsf(dz_rel);
            if (a_dz <= in_k_cut) {
                const float wb = w_xy * expf(-(dz_rel * dz_rel) * inv_2box2);
                const double wbd = static_cast<double>(wb);
                const double drd = static_cast<double>(dz_rel);
                atomicAdd(&s_box_w[k][0], wbd);
                atomicAdd(&s_box_w[k][1], wbd * drd);
                atomicAdd(&s_box_w[k][2], wbd * drd * drd);
            }
            if (in_tight && a_dz <= halo_cut) {
                atomicAdd(&s_box_cnt[k][1], 1.0f);
                if (a_dz <= strict_cut) {
                    atomicAdd(&s_box_cnt[k][0], 1.0f);
                }
            }
            const float dz_rel_norm = dz_rel * inv_half_h;
            #pragma unroll
            for (int s = 0; s < SUB_BANDS; ++s) {
                const float dr_s = dz_rel - sc_vals[s];
                if (fabsf(dr_s) <= sub_cut) {
                    const float ws = w_xy * expf(-(dr_s * dr_s) * inv_2sb2);
                    atomicAdd(&s_sub[k][s][0], ws);
                    atomicAdd(&s_sub[k][s][1], ws * rcs);
                    atomicAdd(&s_sub[k][s][2], ws * vrc);
                    atomicAdd(&s_sub[k][s][3], ws * tm);
                    atomicAdd(&s_sub[k][s][4], ws * abs_ul_c);
                    atomicAdd(&s_sub[k][s][5], ws * abs_uw_c);
                    atomicAdd(&s_sub[k][s][6], ws * dz_rel_norm);
                }
            }
        }
    }

    if (local_cnt > 0.0) {
        atomicAdd(&s_col_cnt, local_cnt);
        atomicAdd(&s_col_dz, local_dz);
        atomicAdd(&s_col_dz2, local_dz2);
        atomicMinFloat(&s_col_min, local_min);
        atomicMaxFloat(&s_col_max, local_max);
    }
    __syncthreads();

    if (tid == 0) {
        float* out_col = rad_col + bm * 10;
        const double cnt_d = s_col_cnt;
        const float cnt = static_cast<float>(cnt_d);
        const float has_col = (cnt_d > 0.5) ? 1.0f : 0.0f;
        const double denom_d = fmax(cnt_d, 1.0);
        const float denom = static_cast<float>(denom_d);
        const double mean_d = (s_col_dz / denom_d) * static_cast<double>(has_col);
        const double var_d = (cnt_d > 1.5) ? fmax((s_col_dz2 / denom_d) - mean_d * mean_d, 0.0) : 0.0;
        const float mean_dz = static_cast<float>(mean_d);
        const float std_dz = static_cast<float>(sqrt(var_d));
        const float dz_min = (has_col > 0.5f) ? s_col_min : 0.0f;
        const float dz_max = (has_col > 0.5f) ? s_col_max : 0.0f;

        const float q_targets[5] = {0.10f, 0.25f, 0.50f, 0.75f, 0.90f};
        float q_vals[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        bool q_found[5] = {false, false, false, false, false};
        float running = 0.0f;
        for (int b_i = 0; b_i < HIST_BINS; ++b_i) {
            running += s_hist[b_i];
            float cdf = running / denom;
            #pragma unroll
            for (int qi = 0; qi < 5; ++qi) {
                if (!q_found[qi] && cdf >= q_targets[qi]) {
                    q_vals[qi] = (static_cast<float>(b_i) * (5.6f / 56.0f) - 2.8f) * has_col;
                    q_found[qi] = true;
                }
            }
        }
        out_col[0] = log1pf(cnt);
        out_col[1] = dz_min;
        out_col[2] = q_vals[0];
        out_col[3] = q_vals[1];
        out_col[4] = q_vals[2];
        out_col[5] = q_vals[3];
        out_col[6] = q_vals[4];
        out_col[7] = dz_max;
        out_col[8] = mean_dz;
        out_col[9] = std_dz;
    }

    if (tid < K_dz) {
        const int k = tid;
        float* out_h = rad_hyp + (static_cast<size_t>(bm) * K_dz + k) * 32;
        float d_band[3];
        #pragma unroll
        for (int s = 0; s < SUB_BANDS; ++s) {
            const float wsum = s_sub[k][s][0];
            const float den = fmaxf(wsum, 1e-4f);
            const float hk = (wsum > 1e-4f) ? 1.0f : 0.0f;
            d_band[s] = wsum;
            const int base = s * 8;
            out_h[base + 0] = log1pf(wsum);
            out_h[base + 1] = (s_sub[k][s][1] / den) * hk;
            out_h[base + 2] = (s_sub[k][s][2] / den) * hk;
            out_h[base + 3] = (s_sub[k][s][3] / den) * hk;
            out_h[base + 4] = (s_sub[k][s][4] / den) * hk;
            out_h[base + 5] = (s_sub[k][s][5] / den) * hk;
            out_h[base + 6] = (s_sub[k][s][6] / den) * hk;
            out_h[base + 7] = hk;
        }
        const double w_box_d = s_box_w[k][0];
        const float w_box_sum = static_cast<float>(w_box_d);
        const float has_k = (w_box_d > 1e-4) ? 1.0f : 0.0f;
        const double den_k_d = fmax(w_box_d, 1e-4);
        const double mean_dz_d = (s_box_w[k][1] / den_k_d) * static_cast<double>(has_k);
        const double var_dz_d = fmax((s_box_w[k][2] / den_k_d) - mean_dz_d * mean_dz_d, 0.0) * static_cast<double>(has_k);
        const float mean_dz_rel = static_cast<float>(mean_dz_d);
        const float std_dz_rel = static_cast<float>(sqrt(var_dz_d));
        const float tot_d = fmaxf(d_band[0] + d_band[1] + d_band[2], 1e-4f);
        const float in_strict = s_box_cnt[k][0];
        const float in_halo = fmaxf(s_box_cnt[k][1], 1.0f);
        const float bal_tb = (d_band[2] - d_band[0]) / tot_d;

        out_h[24] = log1pf(w_box_sum);
        out_h[25] = d_band[0] / tot_d;
        out_h[26] = d_band[1] / tot_d;
        out_h[27] = d_band[2] / tot_d;
        out_h[28] = mean_dz_rel * inv_half_h;
        out_h[29] = std_dz_rel * inv_half_h;
        out_h[30] = in_strict / in_halo;
        out_h[31] = bal_tb;
    }
}

}  // namespace

extern "C" int ug_vernier_radar_features_launch(
    const float* proposals,
    const float* raw_points,
    const uint8_t* pt_mask,
    const float* dz_grid,
    float* rad_hyp,
    float* rad_col,
    int B,
    int M,
    int N,
    int C_pt,
    int K_dz,
    void* cuda_stream
) {
    if (K_dz <= 0 || K_dz > MAX_K_DZ) return -1;
    const int total_blocks = B * M;
    if (total_blocks <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    ug_vernier_radar_features_kernel<128><<<total_blocks, 128, 0, stream>>>(
        proposals, raw_points, pt_mask, dz_grid, rad_hyp, rad_col, B, M, N, C_pt, K_dz
    );
    return static_cast<int>(cudaGetLastError());
}
