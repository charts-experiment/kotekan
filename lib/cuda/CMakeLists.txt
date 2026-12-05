project(kotekan_cuda)

# CMAKE_CUDA_ARCHITECTURES defaults to 86 (cmake/Features/FeatureGPU.cmake); build the node
# binary with -DCMAKE_CUDA_ARCHITECTURES=native. CUDA_ARCHITECTURE(S) are accepted as aliases.
if(DEFINED CUDA_ARCHITECTURE AND NOT "${CUDA_ARCHITECTURE}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCHITECTURE})
elseif(DEFINED CUDA_ARCHITECTURES AND NOT "${CUDA_ARCHITECTURES}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCHITECTURES})
endif()

add_library(
    kotekan_cuda
    # Core
    # Non-generated source files:
    cudaCommand.cpp
    cudaDeviceInterface.cpp
    cudaEventContainer.cpp
    cudaProcess.cpp
    NDArrayBuffer.cpp
    NDArrayRingBuffer.cpp
    cudaInputData.cpp
    cudaOutputData.cpp
    cudaOutputDataZero.cpp
    cudaSyncStream.cpp
    cudaSyncInput.cpp
    cudaSyncOutput.cpp
    cudaCalcFRB2Weights.cpp
    cudaCalcFRB2WeightsKernel.cu
    testCalcFRB2Weights.cpp
    cudaCopyFromRingbuffer.cpp
    cudaCopyToRingbuffer.cpp
    cudaCopyNToRingbuffer.cpp
    cudaFRBBeamReformer.cpp
    gpuSimulateCudaUpchannelizer.cpp
    upchannelizeReference.cpp
    cudaHFB1Accumulate.cpp
    cudaHFB1Accumulate.cu
    cudaMemsetInt.cu
    chordMVPSetup.cpp
    cudaPLMaskAccumulator.cpp
    cudaPLMaskBasebandBeamformer.cpp
    cudaPLMaskBasebandBeamformer.cu
    cudaPLMaskExpander.cpp
    cudaPLMaskFRB1.cpp
    cudaPLMaskFRB1.cu
    testPLMaskFRB1.cpp
    cudaPLMaskUpchannelizer.cpp
    cudaPLMaskUpchannelizer.cu
    testPLMaskBasebandBeamformer.cpp
    testPLMaskUpchannelizer.cpp
    testUpchanAlignment.cpp
    cudaPL1bitCorrelator.cpp
    # PilotProxy DTV pilot-tone detector (vendored kernel core in
# external/pilotproxy, linked via libexternal)
    cudaPilotProxyDetector.cpp
    cudaPilotProxyPacker.cu
    testPilotProxyDetector.cpp
    cudaQuantize4.cpp
    cudaQuantize8.cpp
    cudaQuantize8Chime.cpp
    cudaQuantizeKernel4.cu
    cudaQuantizeKernel8.cu
    cudaQuantizeKernel8Chime.cu
    testQuantizeKernel4.cpp
    testQuantizeKernel8.cpp
    testQuantizeKernel8Chime.cpp
    cudaRFIS012.cpp
    cudaRFIS012bar.cpp
    cudaRFIS012tilde.cpp
    cudaRFISKbar.cpp
    cudaRFISKtilde.cpp
    cudaShuffleAstron.cu
    cudaCorrelatorAstron.cpp
    cudaBeamTrackerV5.cu
    cudaBeamTrackerCommand.cpp
    cudaVisibilityCalibrator.cu
    cudaVisibilityCalibrator.cpp
    cudaDirectBeamTracker.cu
    cudaDirectBeamTrackerCommand.cpp
    cudaAntennaMask.cu
    cudaAntennaMaskCommand.cpp
    cudaBiSLC.cu
    cudaBiSLCCommand.cpp
    cudaTransientTrigger.cu
    cudaTransientTriggerCommand.cpp
    cudaRfiMitigation.cu
    cudaRfiMitigationCommand.cpp
    cudaPirateBeamQuantize.cu
    cudaPirateBeamQuantizeCommand.cpp
    cudaBeamUpchannelize.cu
    cudaBeamUpchannelizeCommand.cpp
    # CHARTS-generated kernels:
    cudaBasebandBeamformer_charts.cpp
    cudaBasebandBeamformer_chord.cpp
    cudaCHIMEFRBBeamformer_chime_U128_K4.cpp
    cudaCHIMEFRBBeamformer_chime_U128_K8.cpp
    cudaCHIMEFRBBeamformer_chime_U16_K4.cpp
    cudaCHIMEFRBBeamformer_chime_U16_K8.cpp
    cudaFRBBeamformer_charts_U32.cpp
    cudaFRBBeamformer_chord_U1.cpp
    cudaFRBBeamformer_chord_U128.cpp
    cudaFRBBeamformer_chord_U16.cpp
    cudaFRBBeamformer_chord_U2.cpp
    cudaFRBBeamformer_chord_U32.cpp
    cudaFRBBeamformer_chord_U4.cpp
    cudaFRBBeamformer_chord_U64.cpp
    cudaFRBBeamformer_chord_U8.cpp
    cudaUpchannelizer_charts_U32_K4.cpp
    cudaUpchannelizer_chord_U128_K4.cpp
    cudaUpchannelizer_chord_U16_K4.cpp
    cudaUpchannelizer_chord_U2_K4.cpp
    cudaUpchannelizer_chord_U32_K4.cpp
    cudaUpchannelizer_chord_U64_K4.cpp
    cudaUpchannelizer_chord_U8_K4.cpp
)

# Per-architecture gencode flags are derived from CMAKE_CUDA_ARCHITECTURES (set above); keep
# -lineinfo for profiling/debug symbols.
target_compile_options(kotekan_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_dependencies(kotekan_cuda kotekan_gpu)

# cudaPilotProxyDetector checks its runtime bundle with OpenSSL SHA-256 (found in lib/core).
if(OPENSSL_CRYPTO_LIBRARY)
    target_link_libraries(kotekan_cuda PRIVATE ${OPENSSL_CRYPTO_LIBRARY})
endif()

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --forward-unknown-to-host-compiler")

target_include_directories(kotekan_cuda INTERFACE ${CUDAToolkit_INCLUDE_DIRS})
target_include_directories(kotekan_cuda PUBLIC .)

if(DEFINED CUDAToolkit_INCLUDE_DIRS)
    target_compile_definitions(kotekan_cuda
                               PRIVATE KOTEKAN_CUDA_INCLUDE_DIRS="${CUDAToolkit_INCLUDE_DIRS}")
endif()
