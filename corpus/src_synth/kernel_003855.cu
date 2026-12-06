// task: BFS for finding shortest path to all nodes in a component (int distances)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define MAX_QUEUE_SIZE 1024

__device__ void enqueue(int* queue, int& front, int& rear, int value) {
    if ((rear + 1) % MAX_QUEUE_SIZE != front) {
        queue[(rear + 1) % MAX_QUEUE_SIZE] = value;
        rear = (rear + 1) % MAX_QUEUE_SIZE;
    }
}

__device__ int dequeue(int* queue, int& front, int& rear) {
    if (front == rear) return -1; // Queue is empty
    int value = queue[front];
    front = (front + 1) % MAX_QUEUE_SIZE;
    return value;
}

extern "C" __global__ void kernel_entry(int* grid, int width, int height, int startX, int startY, int* distances, int* visited) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    __shared__ int sharedQueue[MAX_QUEUE_SIZE];
    __shared__ int front, rear;

    if (threadIdx.x == 0) {
        front = rear = -1;
        visited[idx] = 0;
        distances[idx] = -1;
    }
    __syncthreads();

    if (idx == startX * width + startY) {
        enqueue(sharedQueue, front, rear, idx);
        distances[idx] = 0;
        visited[idx] = 1;
    }

    int current;
    while (front != rear && (current = dequeue(sharedQueue, front, rear)) >= 0) {
        const int x = current % width;
        const int y = current / width;

        if (x > 0 && grid[y * width + x - 1] == 0 && !visited[(y * width + x - 1)]) {
            distances[current - 1] = distances[current] + 1; // Removed __syncthreads()
            enqueue(sharedQueue, front, rear, current - 1);
            visited[current - 1] = 1;
        }
        if (x < width - 1 && grid[y * width + x + 1] == 0 && !visited[(y * width + x + 1)]) {
            distances[current + 1] = distances[current] + 1; // Removed __syncthreads()
            enqueue(sharedQueue, front, rear, current + 1);
            visited[current + 1] = 1;
        }
        if (y > 0 && grid[(y - 1) * width + x] == 0 && !visited[(y - 1) * width + x]) {
            distances[current - width] = distances[current] + 1; // Removed __syncthreads()
            enqueue(sharedQueue, front, rear, current - width);
            visited[current - width] = 1;
        }
        if (y < height - 1 && grid[(y + 1) * width + x] == 0 && !visited[(y + 1) * width + x]) {
            distances[current + width] = distances[current] + 1; // Removed __syncthreads()
            enqueue(sharedQueue, front, rear, current + width);
            visited[current + width] = 1;
        }
    }
}
