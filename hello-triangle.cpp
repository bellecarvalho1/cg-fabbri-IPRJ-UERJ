#define VK_USE_PLATFORM_XCB_KHR
#include <vulkan/vulkan.hpp>
#include <xcb/xcb.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr uint32_t kInitialWidth = 800;
constexpr uint32_t kInitialHeight = 600;
constexpr std::size_t kMaxFramesInFlight = 2;
constexpr xcb_keycode_t kEscapeKeycode = 9;

constexpr uint32_t kTriangleVertexCount = 3;
constexpr uint32_t kLetterVertexCount = 24;

struct Vertex {
    std::array<float, 3> pos;
    std::array<float, 4> color;

    static vk::VertexInputBindingDescription getBindingDescription() {
        return vk::VertexInputBindingDescription(0, sizeof(Vertex), vk::VertexInputRate::eVertex);
    }

    static std::array<vk::VertexInputAttributeDescription, 2> getAttributeDescriptions() {
        return {{
            {0, 0, vk::Format::eR32G32B32Sfloat, static_cast<uint32_t>(offsetof(Vertex, pos))},
            {1, 0, vk::Format::eR32G32B32A32Sfloat, static_cast<uint32_t>(offsetof(Vertex, color))}
        }};
    }
};

std::array<float, 4> lerpColor(
    const std::array<float, 4>& a,
    const std::array<float, 4>& b,
    float t
) {
    return {
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t
    };
}

void appendLineLoop(
    std::vector<Vertex>& vertices,
    const std::vector<std::array<float, 2>>& loopPoints,
    float z,
    float yMin,
    float yMax,
    const std::array<float, 4>& topColor,
    const std::array<float, 4>& bottomColor
) {
    auto colorAtY = [&](float y) {
        const float t = std::clamp((y - yMin) / (yMax - yMin), 0.0f, 1.0f);
        return lerpColor(topColor, bottomColor, t);
    };

    for (std::size_t i = 0; i < loopPoints.size(); ++i) {
        const auto& p0 = loopPoints[i];
        const auto& p1 = loopPoints[(i + 1) % loopPoints.size()];
        vertices.push_back({{p0[0], p0[1], z}, colorAtY(p0[1])});
        vertices.push_back({{p1[0], p1[1], z}, colorAtY(p1[1])});
    }
}

std::vector<Vertex> buildSceneVertices() {
    std::vector<Vertex> vertices;
    vertices.reserve(kTriangleVertexCount + kLetterVertexCount);

    // Front translucent triangle (z = 0.2, closer to the camera than the letter I)
    constexpr float kTriangleZ = 0.2f;
    constexpr float kTriangleAlpha = 0.85f;
    vertices.push_back({{-0.20f, -0.55f, kTriangleZ}, {1.0f, 0.0f, 0.0f, kTriangleAlpha}});
    vertices.push_back({{ 0.35f,  0.55f, kTriangleZ}, {0.0f, 1.0f, 0.0f, kTriangleAlpha}});
    vertices.push_back({{-0.75f,  0.55f, kTriangleZ}, {0.0f, 0.0f, 1.0f, kTriangleAlpha}});

    // Wireframe outline of letter "I" (pure line segments, zero area) behind (z = 0.6)
    constexpr float kLetterZ = 0.6f;
    constexpr std::array<float, 4> kTopGold = {0.98f, 0.84f, 0.28f, 1.0f};
    constexpr std::array<float, 4> kBottomGold = {0.90f, 0.54f, 0.14f, 1.0f};

    const std::vector<std::array<float, 2>> letterOutline = {
        {0.08f, -0.50f},
        {0.56f, -0.50f},
        {0.56f, -0.36f},
        {0.39f, -0.36f},
        {0.39f,  0.36f},
        {0.56f,  0.36f},
        {0.56f,  0.50f},
        {0.08f,  0.50f},
        {0.08f,  0.36f},
        {0.25f,  0.36f},
        {0.25f, -0.36f},
        {0.08f, -0.36f}
    };
    appendLineLoop(vertices, letterOutline, kLetterZ, -0.50f, 0.50f, kTopGold, kBottomGold);

    return vertices;
}

struct QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;

    bool isComplete() const {
        return graphicsFamily.has_value() && presentFamily.has_value();
    }
};

struct SwapchainSupportDetails {
    vk::SurfaceCapabilitiesKHR capabilities;
    std::vector<vk::SurfaceFormatKHR> formats;
    std::vector<vk::PresentModeKHR> presentModes;
};

struct XcbWindow {
    xcb_connection_t* connection = nullptr;
    xcb_window_t window = XCB_NONE;
    xcb_atom_t wmProtocolsAtom = XCB_ATOM_NONE;
    xcb_atom_t wmDeleteWindowAtom = XCB_ATOM_NONE;
    uint32_t width = kInitialWidth;
    uint32_t height = kInitialHeight;
    bool shouldClose = false;
    bool framebufferResized = false;

    XcbWindow(uint32_t w, uint32_t h, const char* title) : width(w), height(h) {
        int screenNum = 0;
        connection = xcb_connect(nullptr, &screenNum);
        if (!connection || xcb_connection_has_error(connection)) {
            if (connection) {
                xcb_disconnect(connection);
                connection = nullptr;
            }
            throw std::runtime_error("Failed to connect to X11 server via XCB (check DISPLAY)");
        }

        const xcb_setup_t* setup = xcb_get_setup(connection);
        xcb_screen_iterator_t iter = xcb_setup_roots_iterator(setup);
        for (int i = 0; i < screenNum; ++i) {
            xcb_screen_next(&iter);
        }
        xcb_screen_t* screen = iter.data;
        if (!screen) {
            xcb_disconnect(connection);
            connection = nullptr;
            throw std::runtime_error("Failed to find XCB screen");
        }

        window = xcb_generate_id(connection);
        const uint32_t valueMask = XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK;
        const uint32_t valueList[2] = {
            screen->black_pixel,
            XCB_EVENT_MASK_EXPOSURE | XCB_EVENT_MASK_KEY_PRESS | XCB_EVENT_MASK_STRUCTURE_NOTIFY
        };

        xcb_create_window(
            connection,
            XCB_COPY_FROM_PARENT,
            window,
            screen->root,
            0, 0,
            static_cast<uint16_t>(width),
            static_cast<uint16_t>(height),
            1,
            XCB_WINDOW_CLASS_INPUT_OUTPUT,
            screen->root_visual,
            valueMask,
            valueList
        );

        xcb_change_property(
            connection,
            XCB_PROP_MODE_REPLACE,
            window,
            XCB_ATOM_WM_NAME,
            XCB_ATOM_STRING,
            8,
            static_cast<uint32_t>(std::strlen(title)),
            title
        );

        wmProtocolsAtom = internAtom("WM_PROTOCOLS");
        wmDeleteWindowAtom = internAtom("WM_DELETE_WINDOW");
        if (wmProtocolsAtom != XCB_ATOM_NONE && wmDeleteWindowAtom != XCB_ATOM_NONE) {
            xcb_change_property(
                connection,
                XCB_PROP_MODE_REPLACE,
                window,
                wmProtocolsAtom,
                XCB_ATOM_ATOM,
                32,
                1,
                &wmDeleteWindowAtom
            );
        }

        xcb_map_window(connection, window);
        xcb_flush(connection);
    }

    ~XcbWindow() {
        if (connection) {
            if (window != XCB_NONE) {
                xcb_destroy_window(connection, window);
            }
            xcb_flush(connection);
            xcb_disconnect(connection);
        }
    }

    XcbWindow(const XcbWindow&) = delete;
    XcbWindow& operator=(const XcbWindow&) = delete;

    void pollEvents() {
        while (xcb_generic_event_t* event = xcb_poll_for_event(connection)) {
            handleEvent(event);
            std::free(event);
        }
        if (xcb_connection_has_error(connection)) {
            shouldClose = true;
        }
    }

    void waitEvents() {
        xcb_generic_event_t* event = xcb_wait_for_event(connection);
        if (!event) {
            shouldClose = true;
            return;
        }
        handleEvent(event);
        std::free(event);
        pollEvents();
    }

private:
    xcb_atom_t internAtom(const char* name) const {
        const xcb_intern_atom_cookie_t cookie = xcb_intern_atom(
            connection, 0, static_cast<uint16_t>(std::strlen(name)), name
        );
        xcb_intern_atom_reply_t* reply = xcb_intern_atom_reply(connection, cookie, nullptr);
        if (!reply) {
            return XCB_ATOM_NONE;
        }
        const xcb_atom_t atom = reply->atom;
        std::free(reply);
        return atom;
    }

    void handleEvent(const xcb_generic_event_t* event) {
        const uint8_t responseType = event->response_type & ~0x80u;
        switch (responseType) {
            case XCB_CLIENT_MESSAGE: {
                const auto* cm = reinterpret_cast<const xcb_client_message_event_t*>(event);
                if (cm->data.data32[0] == wmDeleteWindowAtom) {
                    shouldClose = true;
                }
                break;
            }
            case XCB_DESTROY_NOTIFY: {
                shouldClose = true;
                break;
            }
            case XCB_KEY_PRESS: {
                const auto* kp = reinterpret_cast<const xcb_key_press_event_t*>(event);
                if (kp->detail == kEscapeKeycode) {
                    shouldClose = true;
                }
                break;
            }
            case XCB_CONFIGURE_NOTIFY: {
                const auto* cn = reinterpret_cast<const xcb_configure_notify_event_t*>(event);
                const uint32_t newWidth = cn->width;
                const uint32_t newHeight = cn->height;
                if (newWidth != width || newHeight != height) {
                    width = newWidth;
                    height = newHeight;
                    framebufferResized = true;
                }
                break;
            }
            default:
                break;
        }
    }
};

std::vector<char> readBinaryFile(const std::string& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open SPIR-V shader file: " + path);
    }

    const std::streamsize fileSize = file.tellg();
    if (fileSize <= 0 || (fileSize % 4) != 0) {
        throw std::runtime_error("Invalid SPIR-V shader size in: " + path);
    }

    std::vector<char> buffer(static_cast<std::size_t>(fileSize));
    file.seekg(0);
    file.read(buffer.data(), fileSize);
    return buffer;
}

std::vector<char> loadShaderSpirv(const char* localName, const char* fallbackPath) {
    std::ifstream localCheck(localName, std::ios::binary);
    if (localCheck.is_open()) {
        localCheck.close();
        return readBinaryFile(localName);
    }
    if (fallbackPath && fallbackPath[0] != '\0') {
        return readBinaryFile(fallbackPath);
    }
    throw std::runtime_error(std::string("Could not locate SPIR-V shader: ") + localName);
}

bool hasExtension(const std::vector<vk::ExtensionProperties>& available, const char* name) {
    for (const auto& ext : available) {
        if (std::strcmp(ext.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

bool hasLayer(const std::vector<vk::LayerProperties>& available, const char* name) {
    for (const auto& layer : available) {
        if (std::strcmp(layer.layerName, name) == 0) {
            return true;
        }
    }
    return false;
}

class HelloTriangleApp {
public:
    HelloTriangleApp(bool enableValidation, uint64_t maxFrames, bool wireframe)
        : enableValidation_(enableValidation),
          maxFrames_(maxFrames),
          wireframe_(wireframe),
          window_(
              kInitialWidth,
              kInitialHeight,
              wireframe ? "Vulkan Hello Triangle + I (Wireframe)" : "Vulkan Hello Triangle + I"
          ) {}

    ~HelloTriangleApp() {
        cleanup();
    }

    HelloTriangleApp(const HelloTriangleApp&) = delete;
    HelloTriangleApp& operator=(const HelloTriangleApp&) = delete;

    void run() {
        initVulkan();
        mainLoop();
    }

private:
    bool enableValidation_ = false;
    uint64_t maxFrames_ = 0;
    bool wireframe_ = false;
    XcbWindow window_;

    vk::Instance instance_;
    vk::SurfaceKHR surface_;
    vk::PhysicalDevice physicalDevice_;
    vk::Device device_;
    vk::Queue graphicsQueue_;
    vk::Queue presentQueue_;

    vk::SwapchainKHR swapchain_;
    std::vector<vk::Image> swapchainImages_;
    vk::Format swapchainImageFormat_ = vk::Format::eUndefined;
    vk::Extent2D swapchainExtent_{};
    std::vector<vk::ImageView> swapchainImageViews_;

    vk::Format depthFormat_ = vk::Format::eUndefined;
    vk::Image depthImage_;
    vk::DeviceMemory depthImageMemory_;
    vk::ImageView depthImageView_;

    std::vector<vk::Framebuffer> swapchainFramebuffers_;

    vk::RenderPass renderPass_;
    vk::PipelineLayout pipelineLayout_;
    vk::Pipeline trianglePipeline_;
    vk::Pipeline letterPipeline_;

    vk::Buffer vertexBuffer_;
    vk::DeviceMemory vertexMemory_;

    vk::CommandPool commandPool_;
    std::vector<vk::CommandBuffer> commandBuffers_;

    std::vector<vk::Semaphore> imageAvailableSemaphores_;
    std::vector<vk::Semaphore> renderFinishedSemaphores_;
    std::vector<vk::Fence> inFlightFences_;
    std::vector<vk::Fence> imagesInFlight_;
    std::size_t currentFrame_ = 0;

    void initVulkan() {
        createInstance();
        createSurface();
        pickPhysicalDevice();
        createLogicalDevice();
        depthFormat_ = findDepthFormat();
        createSwapchain();
        createImageViews();
        createDepthResources();
        createRenderPass();
        createGraphicsPipelines();
        createFramebuffers();
        createVertexBuffer();
        createCommandPool();
        createCommandBuffers();
        createSyncObjects();
    }

    void mainLoop() {
        uint64_t renderedFrames = 0;
        while (!window_.shouldClose) {
            window_.pollEvents();
            if (window_.shouldClose) {
                break;
            }
            drawFrame();
            ++renderedFrames;
            if (maxFrames_ > 0 && renderedFrames >= maxFrames_) {
                break;
            }
        }
        if (device_) {
            device_.waitIdle();
        }
    }

    void cleanupSwapchain() {
        if (!device_) {
            return;
        }
        for (vk::Framebuffer framebuffer : swapchainFramebuffers_) {
            device_.destroyFramebuffer(framebuffer);
        }
        swapchainFramebuffers_.clear();

        if (depthImageView_) {
            device_.destroyImageView(depthImageView_);
            depthImageView_ = nullptr;
        }
        if (depthImage_) {
            device_.destroyImage(depthImage_);
            depthImage_ = nullptr;
        }
        if (depthImageMemory_) {
            device_.freeMemory(depthImageMemory_);
            depthImageMemory_ = nullptr;
        }

        for (vk::ImageView view : swapchainImageViews_) {
            device_.destroyImageView(view);
        }
        swapchainImageViews_.clear();

        if (swapchain_) {
            device_.destroySwapchainKHR(swapchain_);
            swapchain_ = nullptr;
        }
        swapchainImages_.clear();
    }

    void cleanup() {
        if (device_) {
            device_.waitIdle();
            cleanupSwapchain();

            for (vk::Semaphore sem : renderFinishedSemaphores_) {
                device_.destroySemaphore(sem);
            }
            renderFinishedSemaphores_.clear();

            for (vk::Semaphore sem : imageAvailableSemaphores_) {
                device_.destroySemaphore(sem);
            }
            imageAvailableSemaphores_.clear();

            for (vk::Fence fence : inFlightFences_) {
                device_.destroyFence(fence);
            }
            inFlightFences_.clear();
            imagesInFlight_.clear();

            if (vertexBuffer_) {
                device_.destroyBuffer(vertexBuffer_);
                vertexBuffer_ = nullptr;
            }
            if (vertexMemory_) {
                device_.freeMemory(vertexMemory_);
                vertexMemory_ = nullptr;
            }

            if (commandPool_) {
                device_.destroyCommandPool(commandPool_);
                commandPool_ = nullptr;
            }
            if (letterPipeline_) {
                device_.destroyPipeline(letterPipeline_);
                letterPipeline_ = nullptr;
            }
            if (trianglePipeline_) {
                device_.destroyPipeline(trianglePipeline_);
                trianglePipeline_ = nullptr;
            }
            if (pipelineLayout_) {
                device_.destroyPipelineLayout(pipelineLayout_);
                pipelineLayout_ = nullptr;
            }
            if (renderPass_) {
                device_.destroyRenderPass(renderPass_);
                renderPass_ = nullptr;
            }

            device_.destroy();
            device_ = nullptr;
        }

        if (instance_) {
            if (surface_) {
                instance_.destroySurfaceKHR(surface_);
                surface_ = nullptr;
            }
            instance_.destroy();
            instance_ = nullptr;
        }
    }

    void createInstance() {
        vk::ApplicationInfo appInfo("HelloTriangle", 1, "CG-IPRJ", 1, VK_API_VERSION_1_0);

        const std::vector<vk::ExtensionProperties> availableExts =
            vk::enumerateInstanceExtensionProperties();

        std::vector<const char*> extensions = {
            VK_KHR_SURFACE_EXTENSION_NAME,
            VK_KHR_XCB_SURFACE_EXTENSION_NAME
        };
        for (const char* required : extensions) {
            if (!hasExtension(availableExts, required)) {
                throw std::runtime_error(
                    std::string("Required Vulkan instance extension missing: ") + required
                );
            }
        }

        vk::InstanceCreateFlags flags;
        if (hasExtension(availableExts, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            flags |= vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
        }

        std::vector<const char*> layers;
        if (enableValidation_) {
            constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
            const std::vector<vk::LayerProperties> availableLayers =
                vk::enumerateInstanceLayerProperties();
            if (hasLayer(availableLayers, kValidationLayer)) {
                layers.push_back(kValidationLayer);
            } else {
                std::cerr << "Warning: " << kValidationLayer << " not available.\n";
            }
        }

        vk::InstanceCreateInfo createInfo(
            flags,
            &appInfo,
            static_cast<uint32_t>(layers.size()),
            layers.empty() ? nullptr : layers.data(),
            static_cast<uint32_t>(extensions.size()),
            extensions.data()
        );
        instance_ = vk::createInstance(createInfo);
    }

    void createSurface() {
        vk::XcbSurfaceCreateInfoKHR surfaceInfo({}, window_.connection, window_.window);
        surface_ = instance_.createXcbSurfaceKHR(surfaceInfo);
    }

    QueueFamilyIndices findQueueFamilies(vk::PhysicalDevice device) const {
        QueueFamilyIndices indices;
        const std::vector<vk::QueueFamilyProperties> families = device.getQueueFamilyProperties();

        for (uint32_t i = 0; i < static_cast<uint32_t>(families.size()); ++i) {
            if (families[i].queueFlags & vk::QueueFlagBits::eGraphics) {
                indices.graphicsFamily = i;
            }
            if (device.getSurfaceSupportKHR(i, surface_)) {
                indices.presentFamily = i;
            }
            if (indices.isComplete()) {
                break;
            }
        }
        return indices;
    }

    SwapchainSupportDetails querySwapchainSupport(vk::PhysicalDevice device) const {
        SwapchainSupportDetails details;
        details.capabilities = device.getSurfaceCapabilitiesKHR(surface_);
        details.formats = device.getSurfaceFormatsKHR(surface_);
        details.presentModes = device.getSurfacePresentModesKHR(surface_);
        return details;
    }

    bool isDeviceSuitable(vk::PhysicalDevice device) const {
        const QueueFamilyIndices indices = findQueueFamilies(device);
        if (!indices.isComplete()) {
            return false;
        }

        const std::vector<vk::ExtensionProperties> extensions =
            device.enumerateDeviceExtensionProperties();
        if (!hasExtension(extensions, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
            return false;
        }

        if (wireframe_ && !device.getFeatures().fillModeNonSolid) {
            return false;
        }

        const SwapchainSupportDetails swapchainSupport = querySwapchainSupport(device);
        return !swapchainSupport.formats.empty() && !swapchainSupport.presentModes.empty();
    }

    static int scoreDeviceType(vk::PhysicalDeviceType type) {
        switch (type) {
            case vk::PhysicalDeviceType::eDiscreteGpu: return 4;
            case vk::PhysicalDeviceType::eIntegratedGpu: return 3;
            case vk::PhysicalDeviceType::eVirtualGpu: return 2;
            case vk::PhysicalDeviceType::eCpu: return 1;
            default: return 0;
        }
    }

    void pickPhysicalDevice() {
        const std::vector<vk::PhysicalDevice> devices = instance_.enumeratePhysicalDevices();
        if (devices.empty()) {
            throw std::runtime_error("No Vulkan physical devices found");
        }

        int bestScore = -1;
        for (const vk::PhysicalDevice& dev : devices) {
            if (!isDeviceSuitable(dev)) {
                continue;
            }
            const int score = scoreDeviceType(dev.getProperties().deviceType);
            if (score > bestScore) {
                bestScore = score;
                physicalDevice_ = dev;
            }
        }

        if (!physicalDevice_) {
            throw std::runtime_error("Failed to find a suitable Vulkan GPU for rendering");
        }

        std::cout << "Vulkan GPU: " << physicalDevice_.getProperties().deviceName << "\n";
    }

    void createLogicalDevice() {
        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice_);
        const std::unordered_set<uint32_t> uniqueFamilies = {
            indices.graphicsFamily.value(),
            indices.presentFamily.value()
        };

        const float queuePriority = 1.0f;
        std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;
        queueCreateInfos.reserve(uniqueFamilies.size());
        for (uint32_t family : uniqueFamilies) {
            queueCreateInfos.emplace_back(vk::DeviceQueueCreateFlags{}, family, 1, &queuePriority);
        }

        const std::vector<vk::ExtensionProperties> availableExts =
            physicalDevice_.enumerateDeviceExtensionProperties();
        std::vector<const char*> deviceExtensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
        if (hasExtension(availableExts, "VK_KHR_portability_subset")) {
            deviceExtensions.push_back("VK_KHR_portability_subset");
        }

        vk::PhysicalDeviceFeatures deviceFeatures{};
        if (wireframe_) {
            deviceFeatures.fillModeNonSolid = VK_TRUE;
        }
        vk::DeviceCreateInfo createInfo(
            {},
            static_cast<uint32_t>(queueCreateInfos.size()),
            queueCreateInfos.data(),
            0, nullptr,
            static_cast<uint32_t>(deviceExtensions.size()),
            deviceExtensions.data(),
            &deviceFeatures
        );

        device_ = physicalDevice_.createDevice(createInfo);
        graphicsQueue_ = device_.getQueue(indices.graphicsFamily.value(), 0);
        presentQueue_ = device_.getQueue(indices.presentFamily.value(), 0);
    }

    uint32_t findMemoryType(uint32_t typeFilter, vk::MemoryPropertyFlags properties) const {
        const vk::PhysicalDeviceMemoryProperties memProps = physicalDevice_.getMemoryProperties();
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            const bool typeSupported = (typeFilter & (1u << i)) != 0;
            const bool flagsMatch = (memProps.memoryTypes[i].propertyFlags & properties) == properties;
            if (typeSupported && flagsMatch) {
                return i;
            }
        }
        throw std::runtime_error("Failed to find suitable Vulkan memory type");
    }

    vk::Format findDepthFormat() const {
        const std::array<vk::Format, 3> candidates = {
            vk::Format::eD32Sfloat,
            vk::Format::eD32SfloatS8Uint,
            vk::Format::eD24UnormS8Uint
        };
        for (vk::Format format : candidates) {
            const vk::FormatProperties props = physicalDevice_.getFormatProperties(format);
            if (props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eDepthStencilAttachment) {
                return format;
            }
        }
        throw std::runtime_error("Failed to find a supported depth attachment format");
    }

    static vk::SurfaceFormatKHR chooseSurfaceFormat(
        const std::vector<vk::SurfaceFormatKHR>& formats
    ) {
        for (const auto& format : formats) {
            if (format.format == vk::Format::eB8G8R8A8Srgb &&
                format.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear) {
                return format;
            }
        }
        return formats.front();
    }

    static vk::PresentModeKHR choosePresentMode(
        const std::vector<vk::PresentModeKHR>& presentModes
    ) {
        for (const auto& mode : presentModes) {
            if (mode == vk::PresentModeKHR::eMailbox) {
                return mode;
            }
        }
        return vk::PresentModeKHR::eFifo;
    }

    vk::Extent2D chooseSwapExtent(const vk::SurfaceCapabilitiesKHR& capabilities) const {
        if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
            return capabilities.currentExtent;
        }
        vk::Extent2D extent{window_.width, window_.height};
        extent.width = std::clamp(
            extent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width
        );
        extent.height = std::clamp(
            extent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height
        );
        return extent;
    }

    void createSwapchain() {
        const SwapchainSupportDetails support = querySwapchainSupport(physicalDevice_);
        const vk::SurfaceFormatKHR surfaceFormat = chooseSurfaceFormat(support.formats);
        const vk::PresentModeKHR presentMode = choosePresentMode(support.presentModes);
        const vk::Extent2D extent = chooseSwapExtent(support.capabilities);

        uint32_t imageCount = support.capabilities.minImageCount + 1;
        if (support.capabilities.maxImageCount > 0 &&
            imageCount > support.capabilities.maxImageCount) {
            imageCount = support.capabilities.maxImageCount;
        }

        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice_);
        const std::array<uint32_t, 2> queueFamilyIndices = {
            indices.graphicsFamily.value(),
            indices.presentFamily.value()
        };

        vk::SharingMode sharingMode = vk::SharingMode::eExclusive;
        uint32_t queueIndexCount = 0;
        const uint32_t* queueIndexPtr = nullptr;
        if (indices.graphicsFamily != indices.presentFamily) {
            sharingMode = vk::SharingMode::eConcurrent;
            queueIndexCount = static_cast<uint32_t>(queueFamilyIndices.size());
            queueIndexPtr = queueFamilyIndices.data();
        }

        vk::SwapchainCreateInfoKHR createInfo(
            {},
            surface_,
            imageCount,
            surfaceFormat.format,
            surfaceFormat.colorSpace,
            extent,
            1,
            vk::ImageUsageFlagBits::eColorAttachment,
            sharingMode,
            queueIndexCount,
            queueIndexPtr,
            support.capabilities.currentTransform,
            vk::CompositeAlphaFlagBitsKHR::eOpaque,
            presentMode,
            VK_TRUE
        );

        swapchain_ = device_.createSwapchainKHR(createInfo);
        swapchainImages_ = device_.getSwapchainImagesKHR(swapchain_);
        swapchainImageFormat_ = surfaceFormat.format;
        swapchainExtent_ = extent;
    }

    void createImageViews() {
        swapchainImageViews_.reserve(swapchainImages_.size());
        for (vk::Image image : swapchainImages_) {
            vk::ImageViewCreateInfo viewInfo(
                {},
                image,
                vk::ImageViewType::e2D,
                swapchainImageFormat_,
                vk::ComponentMapping{},
                vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)
            );
            swapchainImageViews_.push_back(device_.createImageView(viewInfo));
        }
    }

    void createDepthResources() {
        vk::ImageCreateInfo imageInfo(
            {},
            vk::ImageType::e2D,
            depthFormat_,
            vk::Extent3D(swapchainExtent_.width, swapchainExtent_.height, 1),
            1,
            1,
            vk::SampleCountFlagBits::e1,
            vk::ImageTiling::eOptimal,
            vk::ImageUsageFlagBits::eDepthStencilAttachment,
            vk::SharingMode::eExclusive,
            0, nullptr,
            vk::ImageLayout::eUndefined
        );
        depthImage_ = device_.createImage(imageInfo);

        const vk::MemoryRequirements memReqs = device_.getImageMemoryRequirements(depthImage_);
        const uint32_t memTypeIndex =
            findMemoryType(memReqs.memoryTypeBits, vk::MemoryPropertyFlagBits::eDeviceLocal);
        depthImageMemory_ = device_.allocateMemory(vk::MemoryAllocateInfo(memReqs.size, memTypeIndex));
        device_.bindImageMemory(depthImage_, depthImageMemory_, 0);

        vk::ImageViewCreateInfo viewInfo(
            {},
            depthImage_,
            vk::ImageViewType::e2D,
            depthFormat_,
            vk::ComponentMapping{},
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1)
        );
        depthImageView_ = device_.createImageView(viewInfo);
    }

    void createRenderPass() {
        vk::AttachmentDescription colorAttachment(
            {},
            swapchainImageFormat_,
            vk::SampleCountFlagBits::e1,
            vk::AttachmentLoadOp::eClear,
            vk::AttachmentStoreOp::eStore,
            vk::AttachmentLoadOp::eDontCare,
            vk::AttachmentStoreOp::eDontCare,
            vk::ImageLayout::eUndefined,
            vk::ImageLayout::ePresentSrcKHR
        );

        vk::AttachmentDescription depthAttachment(
            {},
            depthFormat_,
            vk::SampleCountFlagBits::e1,
            vk::AttachmentLoadOp::eClear,
            vk::AttachmentStoreOp::eDontCare,
            vk::AttachmentLoadOp::eDontCare,
            vk::AttachmentStoreOp::eDontCare,
            vk::ImageLayout::eUndefined,
            vk::ImageLayout::eDepthStencilAttachmentOptimal
        );

        vk::AttachmentReference colorAttachmentRef(0, vk::ImageLayout::eColorAttachmentOptimal);
        vk::AttachmentReference depthAttachmentRef(1, vk::ImageLayout::eDepthStencilAttachmentOptimal);

        vk::SubpassDescription subpass(
            {},
            vk::PipelineBindPoint::eGraphics,
            0, nullptr,
            1, &colorAttachmentRef,
            nullptr,
            &depthAttachmentRef
        );

        vk::SubpassDependency dependency(
            VK_SUBPASS_EXTERNAL,
            0,
            vk::PipelineStageFlagBits::eColorAttachmentOutput |
            vk::PipelineStageFlagBits::eEarlyFragmentTests,
            vk::PipelineStageFlagBits::eColorAttachmentOutput |
            vk::PipelineStageFlagBits::eEarlyFragmentTests,
            {},
            vk::AccessFlagBits::eColorAttachmentWrite |
            vk::AccessFlagBits::eDepthStencilAttachmentWrite
        );

        const std::array<vk::AttachmentDescription, 2> attachments = {
            colorAttachment,
            depthAttachment
        };
        vk::RenderPassCreateInfo renderPassInfo(
            {},
            static_cast<uint32_t>(attachments.size()),
            attachments.data(),
            1, &subpass,
            1, &dependency
        );
        renderPass_ = device_.createRenderPass(renderPassInfo);
    }

    vk::ShaderModule createShaderModule(const std::vector<char>& code) const {
        vk::ShaderModuleCreateInfo createInfo(
            {},
            code.size(),
            reinterpret_cast<const uint32_t*>(code.data())
        );
        return device_.createShaderModule(createInfo);
    }

    vk::Pipeline buildGraphicsPipeline(
        const std::array<vk::PipelineShaderStageCreateInfo, 2>& shaderStages,
        vk::PrimitiveTopology topology,
        vk::PolygonMode polygonMode,
        vk::CullModeFlags cullMode,
        bool enableBlend,
        bool depthWrite
    ) const {
        const vk::VertexInputBindingDescription bindingDesc = Vertex::getBindingDescription();
        const std::array<vk::VertexInputAttributeDescription, 2> attrDescs =
            Vertex::getAttributeDescriptions();

        vk::PipelineVertexInputStateCreateInfo vertexInputInfo(
            {},
            1, &bindingDesc,
            static_cast<uint32_t>(attrDescs.size()), attrDescs.data()
        );
        vk::PipelineInputAssemblyStateCreateInfo inputAssembly(
            {}, topology, VK_FALSE
        );

        vk::PipelineViewportStateCreateInfo viewportState({}, 1, nullptr, 1, nullptr);

        vk::PipelineRasterizationStateCreateInfo rasterizer(
            {},
            VK_FALSE,
            VK_FALSE,
            polygonMode,
            cullMode,
            vk::FrontFace::eClockwise,
            VK_FALSE,
            0.0f, 0.0f, 0.0f,
            1.0f
        );

        vk::PipelineMultisampleStateCreateInfo multisampling(
            {}, vk::SampleCountFlagBits::e1, VK_FALSE
        );

        vk::PipelineDepthStencilStateCreateInfo depthStencil(
            {},
            VK_TRUE,
            depthWrite ? VK_TRUE : VK_FALSE,
            vk::CompareOp::eLess,
            VK_FALSE,
            VK_FALSE
        );

        vk::PipelineColorBlendAttachmentState colorBlendAttachment(
            enableBlend ? VK_TRUE : VK_FALSE,
            enableBlend ? vk::BlendFactor::eSrcAlpha : vk::BlendFactor::eOne,
            enableBlend ? vk::BlendFactor::eOneMinusSrcAlpha : vk::BlendFactor::eZero,
            vk::BlendOp::eAdd,
            vk::BlendFactor::eOne,
            vk::BlendFactor::eZero,
            vk::BlendOp::eAdd,
            vk::ColorComponentFlagBits::eR |
            vk::ColorComponentFlagBits::eG |
            vk::ColorComponentFlagBits::eB |
            vk::ColorComponentFlagBits::eA
        );

        vk::PipelineColorBlendStateCreateInfo colorBlending(
            {}, VK_FALSE, vk::LogicOp::eCopy, 1, &colorBlendAttachment
        );

        const std::array<vk::DynamicState, 2> dynamicStates = {
            vk::DynamicState::eViewport,
            vk::DynamicState::eScissor
        };
        vk::PipelineDynamicStateCreateInfo dynamicState(
            {}, static_cast<uint32_t>(dynamicStates.size()), dynamicStates.data()
        );

        vk::GraphicsPipelineCreateInfo pipelineInfo(
            {},
            static_cast<uint32_t>(shaderStages.size()),
            shaderStages.data(),
            &vertexInputInfo,
            &inputAssembly,
            nullptr,
            &viewportState,
            &rasterizer,
            &multisampling,
            &depthStencil,
            &colorBlending,
            &dynamicState,
            pipelineLayout_,
            renderPass_,
            0
        );

        auto result = device_.createGraphicsPipeline({}, pipelineInfo);
        if (result.result != vk::Result::eSuccess) {
            throw std::runtime_error("Failed to create Vulkan graphics pipeline");
        }
        return result.value;
    }

    void createGraphicsPipelines() {
#ifdef HELLO_TRIANGLE_VERT_SPV_PATH
        const char* vertFallback = HELLO_TRIANGLE_VERT_SPV_PATH;
#else
        const char* vertFallback = nullptr;
#endif
#ifdef HELLO_TRIANGLE_FRAG_SPV_PATH
        const char* fragFallback = HELLO_TRIANGLE_FRAG_SPV_PATH;
#else
        const char* fragFallback = nullptr;
#endif

        const std::vector<char> vertCode =
            loadShaderSpirv("hello-triangle.vert.spv", vertFallback);
        const std::vector<char> fragCode =
            loadShaderSpirv("hello-triangle.frag.spv", fragFallback);

        vk::ShaderModule vertModule = createShaderModule(vertCode);
        vk::ShaderModule fragModule = createShaderModule(fragCode);

        try {
            const std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStages = {{
                {{}, vk::ShaderStageFlagBits::eVertex, vertModule, "main"},
                {{}, vk::ShaderStageFlagBits::eFragment, fragModule, "main"}
            }};

            pipelineLayout_ = device_.createPipelineLayout(vk::PipelineLayoutCreateInfo{});

            trianglePipeline_ = buildGraphicsPipeline(
                shaderStages,
                vk::PrimitiveTopology::eTriangleList,
                wireframe_ ? vk::PolygonMode::eLine : vk::PolygonMode::eFill,
                wireframe_ ? vk::CullModeFlagBits::eNone : vk::CullModeFlagBits::eBack,
                true,
                false
            );
            letterPipeline_ = buildGraphicsPipeline(
                shaderStages,
                vk::PrimitiveTopology::eLineList,
                vk::PolygonMode::eFill,
                vk::CullModeFlagBits::eNone,
                false,
                true
            );

            device_.destroyShaderModule(fragModule);
            device_.destroyShaderModule(vertModule);
        } catch (...) {
            device_.destroyShaderModule(fragModule);
            device_.destroyShaderModule(vertModule);
            throw;
        }
    }

    void createFramebuffers() {
        swapchainFramebuffers_.reserve(swapchainImageViews_.size());
        for (vk::ImageView view : swapchainImageViews_) {
            const std::array<vk::ImageView, 2> attachments = {view, depthImageView_};
            vk::FramebufferCreateInfo framebufferInfo(
                {},
                renderPass_,
                static_cast<uint32_t>(attachments.size()),
                attachments.data(),
                swapchainExtent_.width,
                swapchainExtent_.height,
                1
            );
            swapchainFramebuffers_.push_back(device_.createFramebuffer(framebufferInfo));
        }
    }

    void createVertexBuffer() {
        const std::vector<Vertex> vertices = buildSceneVertices();
        const vk::DeviceSize bufferSize = sizeof(Vertex) * vertices.size();

        vk::BufferCreateInfo bufferInfo(
            {},
            bufferSize,
            vk::BufferUsageFlagBits::eVertexBuffer,
            vk::SharingMode::eExclusive
        );
        vertexBuffer_ = device_.createBuffer(bufferInfo);

        const vk::MemoryRequirements memReqs = device_.getBufferMemoryRequirements(vertexBuffer_);
        const uint32_t memTypeIndex = findMemoryType(
            memReqs.memoryTypeBits,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent
        );
        vertexMemory_ = device_.allocateMemory(vk::MemoryAllocateInfo(memReqs.size, memTypeIndex));
        device_.bindBufferMemory(vertexBuffer_, vertexMemory_, 0);

        void* mapped = device_.mapMemory(vertexMemory_, 0, bufferSize);
        std::memcpy(mapped, vertices.data(), static_cast<std::size_t>(bufferSize));
        device_.unmapMemory(vertexMemory_);
    }

    void createCommandPool() {
        const QueueFamilyIndices indices = findQueueFamilies(physicalDevice_);
        vk::CommandPoolCreateInfo poolInfo(
            vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
            indices.graphicsFamily.value()
        );
        commandPool_ = device_.createCommandPool(poolInfo);
    }

    void createCommandBuffers() {
        vk::CommandBufferAllocateInfo allocInfo(
            commandPool_,
            vk::CommandBufferLevel::ePrimary,
            static_cast<uint32_t>(kMaxFramesInFlight)
        );
        commandBuffers_ = device_.allocateCommandBuffers(allocInfo);
    }

    void createSyncObjects() {
        imageAvailableSemaphores_.reserve(kMaxFramesInFlight);
        inFlightFences_.reserve(kMaxFramesInFlight);
        for (std::size_t i = 0; i < kMaxFramesInFlight; ++i) {
            imageAvailableSemaphores_.push_back(device_.createSemaphore(vk::SemaphoreCreateInfo{}));
            inFlightFences_.push_back(
                device_.createFence(vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled))
            );
        }
        createPerImageSyncObjects();
    }

    void createPerImageSyncObjects() {
        for (vk::Semaphore sem : renderFinishedSemaphores_) {
            device_.destroySemaphore(sem);
        }
        renderFinishedSemaphores_.clear();
        renderFinishedSemaphores_.reserve(swapchainImages_.size());
        for (std::size_t i = 0; i < swapchainImages_.size(); ++i) {
            renderFinishedSemaphores_.push_back(device_.createSemaphore(vk::SemaphoreCreateInfo{}));
        }
        imagesInFlight_.assign(swapchainImages_.size(), vk::Fence{});
    }

    void recreateSwapchain() {
        while ((window_.width == 0 || window_.height == 0) && !window_.shouldClose) {
            window_.waitEvents();
        }
        if (window_.shouldClose) {
            return;
        }

        device_.waitIdle();
        cleanupSwapchain();
        createSwapchain();
        createImageViews();
        createDepthResources();
        createFramebuffers();
        createPerImageSyncObjects();
    }

    void recordCommandBuffer(vk::CommandBuffer cmd, uint32_t imageIndex) const {
        cmd.begin(vk::CommandBufferBeginInfo{});

        const std::array<vk::ClearValue, 2> clearValues = {
            vk::ClearColorValue(std::array<float, 4>{0.08f, 0.09f, 0.12f, 1.0f}),
            vk::ClearDepthStencilValue(1.0f, 0)
        };
        vk::RenderPassBeginInfo renderPassInfo(
            renderPass_,
            swapchainFramebuffers_[imageIndex],
            vk::Rect2D({0, 0}, swapchainExtent_),
            static_cast<uint32_t>(clearValues.size()),
            clearValues.data()
        );

        cmd.beginRenderPass(renderPassInfo, vk::SubpassContents::eInline);

        vk::Viewport viewport(
            0.0f, 0.0f,
            static_cast<float>(swapchainExtent_.width),
            static_cast<float>(swapchainExtent_.height),
            0.0f, 1.0f
        );
        cmd.setViewport(0, 1, &viewport);

        vk::Rect2D scissor({0, 0}, swapchainExtent_);
        cmd.setScissor(0, 1, &scissor);

        const vk::DeviceSize offset = 0;
        cmd.bindVertexBuffers(0, 1, &vertexBuffer_, &offset);

        // Draw letter "I" (behind at z = 0.6) and triangle (in front at z = 0.2)
        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, letterPipeline_);
        cmd.draw(kLetterVertexCount, 1, kTriangleVertexCount, 0);

        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, trianglePipeline_);
        cmd.draw(kTriangleVertexCount, 1, 0, 0);

        cmd.endRenderPass();
        cmd.end();
    }

    void drawFrame() {
        const vk::Result waitResult =
            device_.waitForFences(1, &inFlightFences_[currentFrame_], VK_TRUE, UINT64_MAX);
        if (waitResult != vk::Result::eSuccess) {
            throw std::runtime_error("waitForFences failed");
        }

        uint32_t imageIndex = 0;
        const vk::Result acquireResult = device_.acquireNextImageKHR(
            swapchain_,
            UINT64_MAX,
            imageAvailableSemaphores_[currentFrame_],
            {},
            &imageIndex
        );
        if (acquireResult == vk::Result::eErrorOutOfDateKHR) {
            recreateSwapchain();
            return;
        }
        if (acquireResult != vk::Result::eSuccess && acquireResult != vk::Result::eSuboptimalKHR) {
            throw std::runtime_error("Failed to acquire swapchain image");
        }

        if (imagesInFlight_[imageIndex]) {
            const vk::Result imgWait =
                device_.waitForFences(1, &imagesInFlight_[imageIndex], VK_TRUE, UINT64_MAX);
            if (imgWait != vk::Result::eSuccess) {
                throw std::runtime_error("waitForFences (image in flight) failed");
            }
        }
        imagesInFlight_[imageIndex] = inFlightFences_[currentFrame_];

        const vk::Result resetResult = device_.resetFences(1, &inFlightFences_[currentFrame_]);
        if (resetResult != vk::Result::eSuccess) {
            throw std::runtime_error("resetFences failed");
        }

        vk::CommandBuffer cmd = commandBuffers_[currentFrame_];
        cmd.reset();
        recordCommandBuffer(cmd, imageIndex);

        const vk::PipelineStageFlags waitStage = vk::PipelineStageFlagBits::eColorAttachmentOutput;
        vk::SubmitInfo submitInfo(
            1, &imageAvailableSemaphores_[currentFrame_],
            &waitStage,
            1, &cmd,
            1, &renderFinishedSemaphores_[imageIndex]
        );
        if (graphicsQueue_.submit(1, &submitInfo, inFlightFences_[currentFrame_]) !=
            vk::Result::eSuccess) {
            throw std::runtime_error("Failed to submit draw command buffer");
        }

        vk::PresentInfoKHR presentInfo(
            1, &renderFinishedSemaphores_[imageIndex],
            1, &swapchain_,
            &imageIndex
        );
        const vk::Result presentResult = presentQueue_.presentKHR(&presentInfo);
        if (presentResult == vk::Result::eErrorOutOfDateKHR ||
            presentResult == vk::Result::eSuboptimalKHR ||
            window_.framebufferResized) {
            window_.framebufferResized = false;
            recreateSwapchain();
        } else if (presentResult != vk::Result::eSuccess) {
            throw std::runtime_error("Failed to present swapchain image");
        }

        currentFrame_ = (currentFrame_ + 1) % kMaxFramesInFlight;
    }
};

} // namespace

int main(int argc, char** argv) {
    bool enableValidation =
#ifdef NDEBUG
        false;
#else
        true;
#endif
    uint64_t maxFrames = 0;
    bool wireframe = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--validate") {
            enableValidation = true;
        } else if (arg == "--no-validate") {
            enableValidation = false;
        } else if (arg == "--wireframe") {
            wireframe = true;
        } else if (arg == "--fill") {
            wireframe = false;
        } else if (arg == "--frames" && i + 1 < argc) {
            maxFrames = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--frames N] [--wireframe | --fill] [--validate | --no-validate]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    try {
        HelloTriangleApp app(enableValidation, maxFrames, wireframe);
        app.run();
        return 0;
    } catch (const vk::SystemError& err) {
        std::cerr << "Vulkan Error: " << err.what() << "\n";
        return 1;
    } catch (const std::exception& err) {
        std::cerr << "Error: " << err.what() << "\n";
        return 1;
    }
}
