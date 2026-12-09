#include <vulkan/vulkan.hpp>

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

std::string formatApiVersion(uint32_t version) {
    std::ostringstream oss;
    oss << VK_API_VERSION_MAJOR(version) << "."
        << VK_API_VERSION_MINOR(version) << "."
        << VK_API_VERSION_PATCH(version);
    return oss.str();
}

std::string formatBytes(vk::DeviceSize bytes) {
    const double mib = static_cast<double>(bytes) / (1024.0 * 1024.0);
    const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    std::ostringstream oss;
    oss << bytes << " B (" << std::fixed << std::setprecision(1) << mib << " MiB";
    if (gib >= 1.0) {
        oss << " / " << std::setprecision(2) << gib << " GiB";
    }
    oss << ")";
    return oss.str();
}

const char* deviceTypeName(vk::PhysicalDeviceType type) {
    switch (type) {
        case vk::PhysicalDeviceType::eIntegratedGpu: return "GPU Integrada";
        case vk::PhysicalDeviceType::eDiscreteGpu:   return "GPU Dedicada";
        case vk::PhysicalDeviceType::eVirtualGpu:    return "GPU Virtual";
        case vk::PhysicalDeviceType::eCpu:           return "CPU (Software/Rasterizador)";
        case vk::PhysicalDeviceType::eOther:
        default:                                     return "Outro";
    }
}

std::string formatMemoryPropertyFlags(vk::MemoryPropertyFlags flags) {
    std::vector<std::string> names;
    if (flags & vk::MemoryPropertyFlagBits::eDeviceLocal)     names.emplace_back("DEVICE_LOCAL");
    if (flags & vk::MemoryPropertyFlagBits::eHostVisible)     names.emplace_back("HOST_VISIBLE");
    if (flags & vk::MemoryPropertyFlagBits::eHostCoherent)    names.emplace_back("HOST_COHERENT");
    if (flags & vk::MemoryPropertyFlagBits::eHostCached)      names.emplace_back("HOST_CACHED");
    if (flags & vk::MemoryPropertyFlagBits::eLazilyAllocated) names.emplace_back("LAZILY_ALLOCATED");
    if (flags & vk::MemoryPropertyFlagBits::eProtected)       names.emplace_back("PROTECTED");
    if (flags & vk::MemoryPropertyFlagBits::eDeviceCoherentAMD) names.emplace_back("DEVICE_COHERENT_AMD");
    if (flags & vk::MemoryPropertyFlagBits::eDeviceUncachedAMD) names.emplace_back("DEVICE_UNCACHED_AMD");

    if (names.empty()) {
        return "Nenhuma";
    }
    std::string out;
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i > 0) out += " | ";
        out += names[i];
    }
    return out;
}

bool hasExtension(const std::unordered_set<std::string>& exts, const char* name) {
    return exts.find(name) != exts.end();
}

void printDeviceSpecs(const vk::PhysicalDevice& device, std::size_t index, uint32_t instanceApiVersion) {
    const vk::PhysicalDeviceProperties baseProps = device.getProperties();
    const uint32_t deviceApiVersion = baseProps.apiVersion;
    const uint32_t effectiveVersion = std::min(instanceApiVersion, deviceApiVersion);

    const std::vector<vk::ExtensionProperties> extProps = device.enumerateDeviceExtensionProperties();
    std::unordered_set<std::string> extNames;
    extNames.reserve(extProps.size());
    for (const auto& ext : extProps) {
        extNames.insert(ext.extensionName.data());
    }

    const bool hasMemBudget = hasExtension(extNames, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const bool hasPciBus = hasExtension(extNames, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    const bool hasDriverProps = (effectiveVersion >= VK_API_VERSION_1_2) ||
                                hasExtension(extNames, VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME);
    const bool hasAmdShaderCore = hasExtension(extNames, VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME);
    const bool hasAmdShaderCore2 = hasExtension(extNames, VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME);
    const bool hasFloat16Int8 = (effectiveVersion >= VK_API_VERSION_1_2) ||
                                hasExtension(extNames, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    const bool hasAmdHalfFloat = hasExtension(extNames, VK_AMD_GPU_SHADER_HALF_FLOAT_EXTENSION_NAME);
    const bool hasSubgroupControl = hasExtension(extNames, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    const bool hasCalibratedTs = hasExtension(extNames, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) ||
                                 hasExtension(extNames, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);

    // Estruturas pNext opcionais para getProperties2
    vk::PhysicalDeviceSubgroupProperties subgroupProps;
    vk::PhysicalDeviceDriverProperties driverProps;
    vk::PhysicalDevicePCIBusInfoPropertiesEXT pciBusProps;
    vk::PhysicalDeviceShaderCorePropertiesAMD amdCoreProps;
    vk::PhysicalDeviceShaderCoreProperties2AMD amdCoreProps2;
    vk::PhysicalDeviceProperties2 queriedProps2;

    if (effectiveVersion >= VK_API_VERSION_1_1) {
        void** tail = &queriedProps2.pNext;
        auto appendProp = [&](auto& s) {
            *tail = &s;
            tail = &s.pNext;
        };
        appendProp(subgroupProps);
        if (hasDriverProps) appendProp(driverProps);
        if (hasPciBus) appendProp(pciBusProps);
        if (hasAmdShaderCore) appendProp(amdCoreProps);
        if (hasAmdShaderCore2) appendProp(amdCoreProps2);
        *tail = nullptr;
        device.getProperties2(&queriedProps2);
    }

    // Features (FP64, FP16/Int8)
    vk::PhysicalDeviceFeatures baseFeatures = device.getFeatures();
    vk::PhysicalDeviceShaderFloat16Int8Features float16Int8Features;
    if (effectiveVersion >= VK_API_VERSION_1_1 && hasFloat16Int8) {
        vk::PhysicalDeviceFeatures2 features2;
        features2.pNext = &float16Int8Features;
        device.getFeatures2(&features2);
        baseFeatures = features2.features;
    }

    // Memoria / VRAM e Budget
    vk::PhysicalDeviceMemoryProperties memProps = device.getMemoryProperties();
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT memBudget;
    bool queriedBudget = false;
    if (effectiveVersion >= VK_API_VERSION_1_1 && hasMemBudget) {
        vk::PhysicalDeviceMemoryProperties2 memProps2;
        memProps2.pNext = &memBudget;
        device.getMemoryProperties2(&memProps2);
        memProps = memProps2.memoryProperties;
        queriedBudget = true;
    }

    std::cout << "====================================================================\n";
    std::cout << "Dispositivo #" << index << ": " << baseProps.deviceName.data() << "\n";
    std::cout << "====================================================================\n";
    std::cout << "  Tipo:               " << deviceTypeName(baseProps.deviceType) << "\n";
    std::cout << "  Vendor ID:          0x" << std::hex << baseProps.vendorID
              << " | Device ID: 0x" << baseProps.deviceID << std::dec << "\n";
    std::cout << "  Vulkan API (dev):   " << formatApiVersion(deviceApiVersion) << "\n";
    std::cout << "  Driver version raw: 0x" << std::hex << baseProps.driverVersion << std::dec << "\n";

    if (effectiveVersion >= VK_API_VERSION_1_1 && hasDriverProps) {
        std::cout << "  Driver:             " << driverProps.driverName.data()
                  << " (" << driverProps.driverInfo.data() << ")\n";
    }
    if (effectiveVersion >= VK_API_VERSION_1_1 && hasPciBus) {
        std::cout << "  Barramento PCI:     "
                  << std::setfill('0') << std::hex
                  << std::setw(4) << pciBusProps.pciDomain << ":"
                  << std::setw(2) << pciBusProps.pciBus << ":"
                  << std::setw(2) << pciBusProps.pciDevice << "."
                  << pciBusProps.pciFunction
                  << std::dec << std::setfill(' ') << "\n";
    }

    std::cout << "\n[Memoria / VRAM (Heaps Vulkan)]\n";
    vk::DeviceSize totalDeviceLocal = 0;
    for (uint32_t h = 0; h < memProps.memoryHeapCount; ++h) {
        const auto& heap = memProps.memoryHeaps[h];
        const bool isDeviceLocal = (heap.flags & vk::MemoryHeapFlagBits::eDeviceLocal) != vk::MemoryHeapFlags{};
        if (isDeviceLocal) {
            totalDeviceLocal += heap.size;
        }
        std::cout << "  Heap " << h << ": " << formatBytes(heap.size)
                  << (isDeviceLocal ? " [DEVICE_LOCAL / VRAM]" : " [Sistema / Host]") << "\n";
        if (queriedBudget) {
            std::cout << "          Budget: " << formatBytes(memBudget.heapBudget[h])
                      << " | Uso atual: " << formatBytes(memBudget.heapUsage[h]) << "\n";
        }
    }
    std::cout << "  Total DEVICE_LOCAL visivel ao Vulkan: " << formatBytes(totalDeviceLocal) << "\n";

    std::cout << "\n  Tipos de memoria disponiveis (" << memProps.memoryTypeCount << "):\n";
    for (uint32_t t = 0; t < memProps.memoryTypeCount; ++t) {
        std::cout << "    Tipo " << std::setw(2) << t << " (Heap " << memProps.memoryTypes[t].heapIndex
                  << "): " << formatMemoryPropertyFlags(memProps.memoryTypes[t].propertyFlags) << "\n";
    }

    std::cout << "\n[Nucleos de Shader / Compute Units / ALUs (Vulkan)]\n";
    if (effectiveVersion >= VK_API_VERSION_1_1 && hasAmdShaderCore) {
        const uint32_t configuredCUs = amdCoreProps.shaderEngineCount *
                                       amdCoreProps.shaderArraysPerEngineCount *
                                       amdCoreProps.computeUnitsPerShaderArray;
        const uint32_t activeCUs = hasAmdShaderCore2 ? amdCoreProps2.activeComputeUnitCount : configuredCUs;
        const uint32_t totalSIMDs = activeCUs * amdCoreProps.simdPerComputeUnit;

        std::cout << "  Extensao:                 VK_AMD_shader_core_properties"
                  << (hasAmdShaderCore2 ? " + VK_AMD_shader_core_properties2" : "") << "\n";
        std::cout << "  Shader Engines:           " << amdCoreProps.shaderEngineCount << "\n";
        std::cout << "  Shader Arrays / Engine:   " << amdCoreProps.shaderArraysPerEngineCount << "\n";
        std::cout << "  CUs / Shader Array:       " << amdCoreProps.computeUnitsPerShaderArray << "\n";
        std::cout << "  Compute Units configurados: " << configuredCUs << "\n";
        if (hasAmdShaderCore2) {
            std::cout << "  Compute Units ativos:     " << amdCoreProps2.activeComputeUnitCount << "\n";
        }
        std::cout << "  SIMDs / Compute Unit:     " << amdCoreProps.simdPerComputeUnit << "\n";
        std::cout << "  Total de SIMDs ativos:    " << totalSIMDs << "\n";
        std::cout << "  Wavefronts / SIMD:        " << amdCoreProps.wavefrontsPerSimd << "\n";
        std::cout << "  Wavefront size:           " << amdCoreProps.wavefrontSize << "\n";
        std::cout << "  SGPRs / SIMD:             " << amdCoreProps.sgprsPerSimd
                  << " | VGPRs / SIMD: " << amdCoreProps.vgprsPerSimd << "\n";

        if (baseProps.vendorID == 0x1002 && amdCoreProps.simdPerComputeUnit == 4 && amdCoreProps.wavefrontSize == 64) {
            // Na arquitetura GCN / Vega (4 SIMDs/CU, wavefront 64 executado em 4 ciclos),
            // cada SIMD possui 16 ALUs vetoriais FP32 (64 ALUs FP32 por CU).
            const uint32_t estimatedFp32Alus = totalSIMDs * 16;
            std::cout << "  ALUs FP32 (GCN/Vega, 16/SIMD): " << estimatedFp32Alus
                      << " (" << activeCUs << " CUs x 64 ALUs/CU)\n";
        } else {
            std::cout << "  Nota: Vulkan informa CUs e SIMDs, mas o nº de lanes por SIMD "
                         "varia conforme a geracao da GPU.\n";
        }
    } else {
        std::cout << "  Extensao VK_AMD_shader_core_properties nao suportada neste dispositivo.\n";
        std::cout << "  Limites de Compute (core):\n";
        std::cout << "    maxComputeWorkGroupInvocations: " << baseProps.limits.maxComputeWorkGroupInvocations << "\n";
        std::cout << "    maxComputeSharedMemorySize:     " << baseProps.limits.maxComputeSharedMemorySize << " B\n";
    }

    std::cout << "\n[Ponto Flutuante e Subgrupos / SIMD]\n";
    std::cout << "  FP32 (shaderFloat32):           Sim (obrigatorio no Vulkan)\n";
    std::cout << "  FP64 (shaderFloat64):           " << (baseFeatures.shaderFloat64 ? "Sim" : "Nao") << "\n";
    if (effectiveVersion >= VK_API_VERSION_1_1 && hasFloat16Int8) {
        std::cout << "  FP16 (shaderFloat16):           " << (float16Int8Features.shaderFloat16 ? "Sim" : "Nao") << "\n";
    } else {
        std::cout << "  FP16 (VK_KHR_shader_float16):   Nao exposto\n";
    }
    std::cout << "  VK_AMD_gpu_shader_half_float:   " << (hasAmdHalfFloat ? "Sim" : "Nao") << "\n";
    if (effectiveVersion >= VK_API_VERSION_1_1) {
        std::cout << "  Subgroup size (SIMD GPU):       " << subgroupProps.subgroupSize << "\n";
    }
    std::cout << "  VK_EXT_subgroup_size_control:   " << (hasSubgroupControl ? "Sim" : "Nao") << "\n";
    std::cout << "  Timestamp period (ns/tick):     " << baseProps.limits.timestampPeriod
              << " (calibrated_timestamps: " << (hasCalibratedTs ? "Sim" : "Nao") << ")\n";
    std::cout << "\n";
}

} // namespace

int main() {
    try {
        uint32_t instanceVersion = VK_API_VERSION_1_0;
        if (vk::enumerateInstanceVersion(&instanceVersion) != vk::Result::eSuccess) {
            instanceVersion = VK_API_VERSION_1_0;
        }
        const uint32_t requestedApiVersion = std::min(instanceVersion, VK_API_VERSION_1_3);

        const std::vector<vk::ExtensionProperties> instExts = vk::enumerateInstanceExtensionProperties();
        bool hasPortabilityEnum = false;
        for (const auto& ext : instExts) {
            if (std::string(ext.extensionName.data()) == VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) {
                hasPortabilityEnum = true;
                break;
            }
        }

        vk::ApplicationInfo appInfo(
            "hello-specs",
            VK_MAKE_VERSION(1, 0, 0),
            "NoEngine",
            VK_MAKE_VERSION(1, 0, 0),
            requestedApiVersion
        );

        std::vector<const char*> enabledExtensions;
        vk::InstanceCreateFlags instanceFlags{};
        if (hasPortabilityEnum) {
            enabledExtensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            instanceFlags |= vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
        }

        vk::InstanceCreateInfo createInfo(
            instanceFlags,
            &appInfo,
            0, nullptr,
            static_cast<uint32_t>(enabledExtensions.size()),
            enabledExtensions.empty() ? nullptr : enabledExtensions.data()
        );

        vk::Instance instance = vk::createInstance(createInfo);

        std::cout << "Vulkan Instance API: " << formatApiVersion(requestedApiVersion)
                  << " (loader: " << formatApiVersion(instanceVersion) << ")\n\n";

        const std::vector<vk::PhysicalDevice> devices = instance.enumeratePhysicalDevices();
        std::cout << "Dispositivos fisicos encontrados: " << devices.size() << "\n\n";

        for (std::size_t i = 0; i < devices.size(); ++i) {
            printDeviceSpecs(devices[i], i, requestedApiVersion);
        }

        std::cout << "--------------------------------------------------------------------\n";
        std::cout << "Metricas NAO expostas pela API Vulkan (exigem APIs do SO ou benchmark):\n";
        std::cout << "  - Clocks dinamicos em MHz/GHz (GPU SCLK, RAM/VRAM MCLK/FCLK, CPU GHz)\n";
        std::cout << "  - Largura de banda fisica da RAM/VRAM em Gb/s ou GB/s (ex: DDR4-3200)\n";
        std::cout << "  - Topologia fisica da CPU (nucleos, threads, caches L1/L2/L3, AVX2/FMA)\n";
        std::cout << "  (Obs.: largura de banda e GFLOPS efetivos na GPU podem ser medidos via\n"
                  << "   Compute Shaders + timestamp queries usando timestampPeriod acima.)\n";

        instance.destroy();
    } catch (const vk::SystemError& err) {
        std::cerr << "Erro Vulkan: " << err.what() << "\n";
        return 1;
    }

    return 0;
}
