#include <iostream>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include <cuda_runtime.h>

#define WIDTH  1024
#define HEIGHT 1024

void blurCPU(const unsigned char* input, unsigned char* output,
    int width, int height) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int sum = 0;
            int count = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = x + dx;
                    int ny = y + dy;
                    if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                        sum += input[ny * width + nx];
                        ++count;
                    }
                }
            }
            output[y * width + x] = static_cast<unsigned char>(sum / count);
        }
    }
}

__global__ void blurCUDA(const unsigned char* input, unsigned char* output,
    int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int sum = 0;
        int count = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = x + dx;
                int ny = y + dy;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    sum += input[ny * width + nx];
                    ++count;
                }
            }
        }
        output[y * width + x] = static_cast<unsigned char>(sum / count);
    }
}

__global__ void blurCUDA_shared(const unsigned char* input, unsigned char* output,
    int width, int height) {
    const int BLOCK_X = 16;
    const int BLOCK_Y = 16;
    const int SHARED_W = BLOCK_X + 2;
    const int SHARED_H = BLOCK_Y + 2;
    __shared__ unsigned char tile[SHARED_H][SHARED_W];

    int x = blockIdx.x * BLOCK_X + threadIdx.x;
    int y = blockIdx.y * BLOCK_Y + threadIdx.y;
    int local_x = threadIdx.x + 1;
    int local_y = threadIdx.y + 1;

    if (x < width && y < height)
        tile[local_y][local_x] = input[y * width + x];

    if (threadIdx.x == 0 && x > 0) {
        tile[local_y][0] = input[y * width + (x - 1)];
    }
    if (threadIdx.x == BLOCK_X - 1 && x < width - 1) {
        tile[local_y][SHARED_W - 1] = input[y * width + (x + 1)];
    }
    if (threadIdx.y == 0 && y > 0) {
        tile[0][local_x] = input[(y - 1) * width + x];
    }
    if (threadIdx.y == BLOCK_Y - 1 && y < height - 1) {
        tile[SHARED_H - 1][local_x] = input[(y + 1) * width + x];
    }
    if (threadIdx.x == 0 && threadIdx.y == 0 && x > 0 && y > 0)
        tile[0][0] = input[(y - 1) * width + (x - 1)];
    if (threadIdx.x == BLOCK_X - 1 && threadIdx.y == 0 && x < width - 1 && y > 0)
        tile[0][SHARED_W - 1] = input[(y - 1) * width + (x + 1)];
    if (threadIdx.x == 0 && threadIdx.y == BLOCK_Y - 1 && x > 0 && y < height - 1)
        tile[SHARED_H - 1][0] = input[(y + 1) * width + (x - 1)];
    if (threadIdx.x == BLOCK_X - 1 && threadIdx.y == BLOCK_Y - 1 && x < width - 1 && y < height - 1)
        tile[SHARED_H - 1][SHARED_W - 1] = input[(y + 1) * width + (x + 1)];

    __syncthreads();

    if (x < width && y < height) {
        int sum = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                sum += tile[local_y + dy][local_x + dx];
            }
        }
        output[y * width + x] = static_cast<unsigned char>(sum / 9);
    }
}

bool verifyBlur(const unsigned char* cpu, const unsigned char* gpu, int size) {
    for (int i = 0; i < size; ++i) {
        if (cpu[i] != gpu[i]) {
            std::cout << "Mismatch at pixel " << i << ": CPU=" << (int)cpu[i]
                << " GPU=" << (int)gpu[i] << std::endl;
            return false;
        }
    }
    return true;
}

int main() {
    const int width = WIDTH, height = HEIGHT;
    const int imgSize = width * height;
    const size_t bytes = imgSize * sizeof(unsigned char);

    unsigned char* h_img = new unsigned char[imgSize];
    unsigned char* h_res_cpu = new unsigned char[imgSize];
    unsigned char* h_res_gpu = new unsigned char[imgSize];
    std::srand(static_cast<unsigned>(std::time(nullptr)));
    for (int i = 0; i < imgSize; ++i)
        h_img[i] = static_cast<unsigned char>(std::rand() % 256);

    auto start_cpu = std::chrono::high_resolution_clock::now();
    blurCPU(h_img, h_res_cpu, width, height);
    auto end_cpu = std::chrono::high_resolution_clock::now();
    double cpu_time = std::chrono::duration<double>(end_cpu - start_cpu).count();
    std::cout << "CPU blur time: " << cpu_time << " sec\n";

    unsigned char* d_input, * d_output;
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);
    cudaMemcpy(d_input, h_img, bytes, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    cudaEvent_t start_gpu, stop_gpu;
    cudaEventCreate(&start_gpu);
    cudaEventCreate(&stop_gpu);

    cudaEventRecord(start_gpu);
    blurCUDA << <blocksPerGrid, threadsPerBlock >> > (d_input, d_output, width, height);
    cudaEventRecord(stop_gpu);
    cudaEventSynchronize(stop_gpu);
    float gpu_time_simple = 0;
    cudaEventElapsedTime(&gpu_time_simple, start_gpu, stop_gpu);
    std::cout << "GPU blur (naive) time: " << gpu_time_simple / 1000.0 << " sec\n";

    cudaMemcpy(h_res_gpu, d_output, bytes, cudaMemcpyDeviceToHost);
    bool ok_simple = verifyBlur(h_res_cpu, h_res_gpu, imgSize);
    if (ok_simple)
        std::cout << "Naive kernel: CORRECT\n";
    else
        std::cout << "Naive kernel: INCORRECT\n";

    cudaEventRecord(start_gpu);
    blurCUDA_shared << <blocksPerGrid, threadsPerBlock >> > (d_input, d_output, width, height);
    cudaEventRecord(stop_gpu);
    cudaEventSynchronize(stop_gpu);
    float gpu_time_shared = 0;
    cudaEventElapsedTime(&gpu_time_shared, start_gpu, stop_gpu);
    std::cout << "GPU blur (shared) time: " << gpu_time_shared / 1000.0 << " sec\n";

    cudaMemcpy(h_res_gpu, d_output, bytes, cudaMemcpyDeviceToHost);
    bool ok_shared = verifyBlur(h_res_cpu, h_res_gpu, imgSize);
    if (ok_shared)
        std::cout << "Shared kernel: CORRECT\n";
    else
        std::cout << "Shared kernel: INCORRECT\n";

    cudaFree(d_input);
    cudaFree(d_output);
    delete[] h_img;
    delete[] h_res_cpu;
    delete[] h_res_gpu;

    cudaEventDestroy(start_gpu);
    cudaEventDestroy(stop_gpu);

    return 0;
}