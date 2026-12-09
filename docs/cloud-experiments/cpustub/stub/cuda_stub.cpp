#include "cuda_runtime.h"
#include <cstdlib>
#include <cstring>
extern "C" {
cudaError_t cudaMalloc(void** a0, size_t a1) { *a0 = std::malloc(a1); return *a0 ? cudaSuccess : cudaErrorMemoryAllocation; }
cudaError_t cudaFree(void* a0) { std::free(a0); return cudaSuccess; }
cudaError_t cudaMemset(void* a0, int a1, size_t a2) { std::memset(a0,a1,a2); return cudaSuccess; }
cudaError_t cudaMemsetAsync(void* a0, int a1, size_t a2, cudaStream_t a3) { std::memset(a0,a1,a2); return cudaSuccess; }
cudaError_t cudaMemcpy(void* a0, const void* a1, size_t a2, cudaMemcpyKind a3) { std::memcpy(a0,a1,a2); return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void* a0, const void* a1, size_t a2, cudaMemcpyKind a3, cudaStream_t a4) { std::memcpy(a0,a1,a2); return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t a0) { return cudaSuccess; }
cudaError_t cudaDeviceSynchronize(void) { return cudaSuccess; }
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
cudaError_t cudaPeekAtLastError(void) { return cudaSuccess; }
cudaError_t cudaGetDevice(int* a0) { *a0 = 0; return cudaSuccess; }
cudaError_t cudaSetDevice(int a0) { return cudaSuccess; }
cudaError_t cudaGetDeviceCount(int* a0) { *a0 = 0; return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t* a0, size_t* a1) { return cudaSuccess; }
cudaError_t cudaHostAlloc(void** a0, size_t a1, unsigned a2) { *a0 = std::malloc(a1); return *a0 ? cudaSuccess : cudaErrorMemoryAllocation; }
cudaError_t cudaFreeHost(void* a0) { std::free(a0); return cudaSuccess; }
cudaError_t cudaMallocHost(void** a0, size_t a1) { *a0 = std::malloc(a1); return *a0 ? cudaSuccess : cudaErrorMemoryAllocation; }
cudaError_t cudaHostRegister(void* a0, size_t a1, unsigned a2) { return cudaSuccess; }
cudaError_t cudaHostUnregister(void* a0) { return cudaSuccess; }
cudaError_t cudaHostGetDevicePointer(void** a0, void* a1, unsigned a2) { *a0 = a1; return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t a0) { return "stub"; }
const char* cudaGetErrorName(cudaError_t a0) { return "stub"; }
cudaError_t cudaEventCreate(cudaEvent_t* a0) { return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* a0, unsigned a1) { return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t a0) { return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t a0, cudaStream_t a1) { return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t a0) { return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t a0) { return cudaSuccess; }
cudaError_t cudaEventElapsedTime(float* a0, cudaEvent_t a1, cudaEvent_t a2) { return cudaSuccess; }
cudaError_t cudaStreamCreate(cudaStream_t* a0) { return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* a0, unsigned a1) { return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t a0) { return cudaSuccess; }
cudaError_t cudaStreamWaitEvent(cudaStream_t a0, cudaEvent_t a1, unsigned a2) { return cudaSuccess; }
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* a0, int a1) { return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* a0, cudaDeviceAttr a1, int a2) { *a0 = 0; return cudaSuccess; }
cudaError_t cudaPointerGetAttributes(void* a0, const void* a1) { return cudaSuccess; }
cudaError_t cudaGetDriverEntryPoint(const char* a0, void** a1, unsigned long long a2, cudaDriverEntryPointQueryResult* a3) { *a1 = nullptr; if (a3) *a3 = cudaDriverEntryPointSymbolNotFound; return cudaErrorUnknown; }
cudaError_t cudaGetDriverEntryPointByVersion(const char* a0, void** a1, unsigned int a2, unsigned long long a3, cudaDriverEntryPointQueryResult* a4) { *a1 = nullptr; if (a4) *a4 = cudaDriverEntryPointSymbolNotFound; return cudaErrorUnknown; }
cudaError_t cudaDeviceGetP2PAttribute(int* a0, cudaDeviceP2PAttr a1, int a2, int a3) { return cudaSuccess; }
cudaError_t cudaDeviceGetPCIBusId(char* a0, int a1, int a2) { return cudaSuccess; }
cudaError_t cudaInitDevice(int a0, unsigned a1, unsigned a2) { return cudaSuccess; }
cudaError_t cudaSetDeviceFlags(unsigned a0) { return cudaSuccess; }
cudaError_t cudaDeviceCanAccessPeer(int* a0, int a1, int a2) { return cudaSuccess; }
cudaError_t cudaDeviceEnablePeerAccess(int a0, unsigned a1) { return cudaSuccess; }
cudaError_t cudaMemcpyPeerAsync(void* a0, int a1, const void* a2, int a3, size_t a4, cudaStream_t a5) { return cudaSuccess; }
}
