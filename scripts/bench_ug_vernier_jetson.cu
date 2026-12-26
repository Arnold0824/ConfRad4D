#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <random>

extern "C" int ug_vernier_radar_features_launch(
    const float* proposals,
    const float* raw_points,
    const unsigned char* pt_mask,
    const float* dz_grid,
    float* rad_hyp,
    float* rad_col,
    int B, int M, int N, int C_pt, int K_dz,
    void* cuda_stream
);

int main() {
    const int B = 1, M = 150, N = 2048, C_pt = 7, K_dz = 9;
    std::mt19937 rng(20261215);
    std::uniform_real_distribution<float> ux(4.f, 45.f), uy(-20.f, 20.f), uz(-1.5f, 0.5f), ul(0.6f, 4.5f), uw(0.5f, 2.2f), uh(1.2f, 2.2f), uyaw(-3.14f, 3.14f), um(0.f, 1.f);

    std::vector<float> h_p(B*M*7), h_pts(B*N*C_pt), h_dz = {-1.6f,-1.2f,-0.8f,-0.4f,0.0f,0.4f,0.8f,1.2f,1.6f};
    std::vector<unsigned char> h_m(B*N);
    for (int i = 0; i < M; ++i) {
        h_p[i*7+0] = ux(rng); h_p[i*7+1] = uy(rng); h_p[i*7+2] = uz(rng);
        h_p[i*7+3] = ul(rng); h_p[i*7+4] = uw(rng); h_p[i*7+5] = uh(rng); h_p[i*7+6] = uyaw(rng);
    }
    for (int j = 0; j < N; ++j) {
        h_pts[j*C_pt+0] = ux(rng); h_pts[j*C_pt+1] = uy(rng); h_pts[j*C_pt+2] = uz(rng);
        h_pts[j*C_pt+3] = 5.f; h_pts[j*C_pt+4] = 0.2f; h_pts[j*C_pt+5] = 0.1f; h_pts[j*C_pt+6] = -0.1f;
        h_m[j] = (um(rng) > 0.08f) ? 1 : 0;
    }

    float *d_p, *d_pts, *d_dz, *d_hyp, *d_col;
    unsigned char* d_m;
    cudaMalloc(&d_p, h_p.size()*sizeof(float));
    cudaMalloc(&d_pts, h_pts.size()*sizeof(float));
    cudaMalloc(&d_dz, h_dz.size()*sizeof(float));
    cudaMalloc(&d_m, h_m.size());
    cudaMalloc(&d_hyp, B*M*K_dz*32*sizeof(float));
    cudaMalloc(&d_col, B*M*10*sizeof(float));
    cudaMemcpy(d_p, h_p.data(), h_p.size()*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pts, h_pts.data(), h_pts.size()*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dz, h_dz.data(), h_dz.size()*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_m, h_m.data(), h_m.size(), cudaMemcpyHostToDevice);

    for (int w = 0; w < 20; ++w) {
        ug_vernier_radar_features_launch(d_p, d_pts, d_m, d_dz, d_hyp, d_col, B, M, N, C_pt, K_dz, nullptr);
    }
    cudaDeviceSynchronize();

    cudaEvent_t st, ed;
    cudaEventCreate(&st); cudaEventCreate(&ed);
    const int ITERS = 200;
    std::vector<float> times(ITERS);
    for (int i = 0; i < ITERS; ++i) {
        cudaEventRecord(st);
        int rc = ug_vernier_radar_features_launch(d_p, d_pts, d_m, d_dz, d_hyp, d_col, B, M, N, C_pt, K_dz, nullptr);
        cudaEventRecord(ed);
        cudaEventSynchronize(ed);
        if (rc != 0) { printf("CUDA ERR %d\n", rc); return 1; }
        cudaEventElapsedTime(&times[i], st, ed);
    }
    float sum = 0.f; for (float t : times) sum += t;
    std::sort(times.begin(), times.end());
    printf("[JETSON ORIN NX sm_87 B=1 M=150 N=2048] mean=%.4f ms | p50=%.4f ms | p95=%.4f ms | p99=%.4f ms\n",
           sum/ITERS, times[ITERS/2], times[(int)(ITERS*0.95)], times[(int)(ITERS*0.99)]);
    cudaFree(d_p); cudaFree(d_pts); cudaFree(d_dz); cudaFree(d_m); cudaFree(d_hyp); cudaFree(d_col);
    return 0;
}
