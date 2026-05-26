#include <iostream>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include <cuda_runtime.h>

void matrixMulCPU(const float* A, const float* B, float* C, int M, int N, int P) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < P; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * P + j];
            }
            C[i * P + j] = sum;
        }
    }
}

__global__ void matrixMulCUDA(const float* A, const float* B, float* C,
    int M, int N, int P) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < P) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * P + col];
        }
        C[row * P + col] = sum;
    }
}

bool verifyResult(const float* cpu, const float* gpu, int size, float eps = 1e-5f) {
    for (int i = 0; i < size; ++i) {
        if (fabs(cpu[i] - gpu[i]) > eps) {
            std::cout << "Mismatch at index " << i << ": CPU=" << cpu[i]
                << " GPU=" << gpu[i] << std::endl;
            return false;
        }
    }
    return true;
}

int main() {
    const int M = 512, N = 512, P = 512;
    const int sizeA = M * N;
    const int sizeB = N * P;
    const int sizeC = M * P;
    const size_t bytesA = sizeA * sizeof(float);
    const size_t bytesB = sizeB * sizeof(float);
    const size_t bytesC = sizeC * sizeof(float);

    float* h_A = new float[sizeA];
    float* h_B = new float[sizeB];
    float* h_C_cpu = new float[sizeC];
    float* h_C_gpu = new float[sizeC];

    std::srand(static_cast<unsigned>(std::time(nullptr)));
    for (int i = 0; i < sizeA; ++i) h_A[i] = static_cast<float>(std::rand()) / RAND_MAX;
    for (int i = 0; i < sizeB; ++i) h_B[i] = static_cast<float>(std::rand()) / RAND_MAX;

    auto start_cpu = std::chrono::high_resolution_clock::now();
    matrixMulCPU(h_A, h_B, h_C_cpu, M, N, P);
    auto end_cpu = std::chrono::high_resolution_clock::now();
    double cpu_time = std::chrono::duration<double>(end_cpu - start_cpu).count();
    std::cout << "CPU time: " << cpu_time << " sec\n";

    float* d_A, * d_B, * d_C;
    cudaMalloc(&d_A, bytesA);
    cudaMalloc(&d_B, bytesB);
    cudaMalloc(&d_C, bytesC);

    cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((P + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    cudaEvent_t start_gpu, stop_gpu;
    cudaEventCreate(&start_gpu);
    cudaEventCreate(&stop_gpu);

    cudaEventRecord(start_gpu);
    matrixMulCUDA << <blocksPerGrid, threadsPerBlock >> > (d_A, d_B, d_C, M, N, P);
    cudaEventRecord(stop_gpu);
    cudaEventSynchronize(stop_gpu);

    float gpu_time = 0;
    cudaEventElapsedTime(&gpu_time, start_gpu, stop_gpu);
    std::cout << "GPU time: " << gpu_time / 1000.0 << " sec\n";

    cudaMemcpy(h_C_gpu, d_C, bytesC, cudaMemcpyDeviceToHost);

    bool ok = verifyResult(h_C_cpu, h_C_gpu, sizeC);
    if (ok)
        std::cout << "Result: MATCH (correct)\n";
    else
        std::cout << "Result: MISMATCH (error)\n";

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    delete[] h_A;
    delete[] h_B;
    delete[] h_C_cpu;
    delete[] h_C_gpu;

    cudaEventDestroy(start_gpu);
    cudaEventDestroy(stop_gpu);

    return 0;
}