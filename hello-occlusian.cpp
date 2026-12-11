#define VK_USE_PLATFORM_XCB_KHR
#include <vulkan/vulkan.hpp>
#include <xcb/xcb.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr uint32_t kInitialWidth = 800;
constexpr uint32_t kInitialHeight = 600;
constexpr std::size_t kMaxFramesInFlight = 2;
constexpr xcb_keycode_t kEscapeKeycode = 9;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDefaultYaw = 0.0f;
constexpr float kDefaultPitch = 0.0f;
constexpr float kDefaultDistance = 2.65f;
constexpr float kMinDistance = 0.65f;
constexpr float kMaxDistance = 12.0f;

constexpr uint32_t kX11KeyEscape = 0xff1b;
constexpr uint32_t kX11KeySpace = 0x0020;
constexpr uint32_t kX11KeyLeft = 0xff51;
constexpr uint32_t kX11KeyUp = 0xff52;
constexpr uint32_t kX11KeyRight = 0xff53;
constexpr uint32_t kX11KeyDown = 0xff54;
constexpr uint32_t kX11KeyPageUp = 0xff55;
constexpr uint32_t kX11KeyPageDown = 0xff56;
constexpr uint32_t kX11KeyPlus = 0x002b;
constexpr uint32_t kX11KeyEqual = 0x003d;
constexpr uint32_t kX11KeyMinus = 0x002d;
constexpr uint32_t kX11KeyKpAdd = 0xffab;
constexpr uint32_t kX11KeyKpSubtract = 0xffad;
constexpr uint32_t kX11KeyA = 0x0061;
constexpr uint32_t kX11KeyAUpper = 0x0041;
constexpr uint32_t kX11KeyD = 0x0064;
constexpr uint32_t kX11KeyDUpper = 0x0044;
constexpr uint32_t kX11KeyR = 0x0072;
constexpr uint32_t kX11KeyRUpper = 0x0052;
constexpr uint32_t kX11KeyS = 0x0073;
constexpr uint32_t kX11KeySUpper = 0x0053;
constexpr uint32_t kX11KeyW = 0x0077;
constexpr uint32_t kX11KeyWUpper = 0x0057;

constexpr uint32_t kTriangleVertexCount = 3;
constexpr uint32_t kLetterIVertexCount = 24;
constexpr uint32_t kLetterVVertexCount = 4;
constexpr uint32_t kLetterVertexCount = kLetterIVertexCount + kLetterVVertexCount;
constexpr uint32_t kMarkerVertexCount = 8;

// Scene Z planes in NDC-style layout (mapped by model matrix to world Z = +0.2 and -0.2)
constexpr float kTriangleZ = 0.2f;
constexpr float kLetterZ = 0.6f;

// Chosen vertex A(V) of letter V (bottom apex of V) in layout coordinates
constexpr std::array<float, 3> kVertexAVLayout = {0.78f, 0.50f, kLetterZ};

// Triangle vertices in layout coordinates
constexpr std::array<std::array<float, 3>, 3> kTriangleLayout = {{
    {-0.20f, -0.55f, kTriangleZ},
    { 0.35f,  0.55f, kTriangleZ},
    {-0.75f,  0.55f, kTriangleZ}
}};

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

Vec3 operator-(const Vec3& a, const Vec3& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

float dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

Vec3 normalize(const Vec3& v) {
    const float lenSq = dot(v, v);
    if (lenSq <= 1e-12f) {
        return {0.0f, 1.0f, 0.0f};
    }
    const float invLen = 1.0f / std::sqrt(lenSq);
    return {v.x * invLen, v.y * invLen, v.z * invLen};
}

struct Mat4 {
    std::array<float, 16> m{};
};

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a.m[k * 4 + row] * b.m[col * 4 + k];
            }
            out.m[col * 4 + row] = sum;
        }
    }
    return out;
}

Vec3 transformPoint(const Mat4& mat, const Vec3& p) {
    return {
        mat.m[0] * p.x + mat.m[4] * p.y + mat.m[8] * p.z + mat.m[12],
        mat.m[1] * p.x + mat.m[5] * p.y + mat.m[9] * p.z + mat.m[13],
        mat.m[2] * p.x + mat.m[6] * p.y + mat.m[10] * p.z + mat.m[14]
    };
}

Mat4 makeLookAt(const Vec3& eye, const Vec3& target, const Vec3& worldUp) {
    const Vec3 f = normalize(target - eye);
    const Vec3 s = normalize(cross(f, worldUp));
    const Vec3 u = cross(s, f);

    Mat4 view{};
    view.m = {
         s.x,  u.x, -f.x, 0.0f,
         s.y,  u.y, -f.y, 0.0f,
         s.z,  u.z, -f.z, 0.0f,
        -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0f
    };
    return view;
}

Mat4 makePerspectiveVulkan(float fovYRad, float aspect, float zNear, float zFar) {
    const float f = 1.0f / std::tan(fovYRad * 0.5f);
    const float depthSpan = zNear - zFar;

    Mat4 proj{};
    proj.m[0] = f / aspect;
    proj.m[5] = -f; // Flip Y for Vulkan clip space.
    proj.m[10] = zFar / depthSpan;
    proj.m[11] = -1.0f;
    proj.m[14] = (zNear * zFar) / depthSpan;
    return proj;
}

struct PushConstants {
    std::array<float, 16> mvp{};
};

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

void appendPolyline(
    std::vector<Vertex>& vertices,
    const std::vector<std::array<float, 2>>& points,
    bool closed,
    float z,
    float yMin,
    float yMax,
    const std::array<float, 4>& topColor,
    const std::array<float, 4>& bottomColor
) {
    if (points.size() < 2) {
        return;
    }
    auto colorAtY = [&](float y) {
        const float t = std::clamp((y - yMin) / (yMax - yMin), 0.0f, 1.0f);
        return lerpColor(topColor, bottomColor, t);
    };

    const std::size_t segmentCount = closed ? points.size() : (points.size() - 1);
    for (std::size_t i = 0; i < segmentCount; ++i) {
        const auto& p0 = points[i];
        const auto& p1 = points[(i + 1) % points.size()];
        vertices.push_back({{p0[0], p0[1], z}, colorAtY(p0[1])});
        vertices.push_back({{p1[0], p1[1], z}, colorAtY(p1[1])});
    }
}

std::vector<Vertex> buildSceneVertices() {
    std::vector<Vertex> vertices;
    vertices.reserve(kTriangleVertexCount + kLetterVertexCount + kMarkerVertexCount);

    // Front translucent triangle (z = 0.2)
    constexpr float kTriangleAlpha = 0.95f;
    vertices.push_back({kTriangleLayout[0], {1.0f, 0.0f, 0.0f, kTriangleAlpha}});
    vertices.push_back({kTriangleLayout[1], {0.0f, 1.0f, 0.0f, kTriangleAlpha}});
    vertices.push_back({kTriangleLayout[2], {0.0f, 0.0f, 1.0f, kTriangleAlpha}});

    // Wireframe outlines of letters "I" and "V" (z = 0.6)
    constexpr std::array<float, 4> kTopGold = {0.98f, 0.84f, 0.28f, 1.0f};
    constexpr std::array<float, 4> kBottomGold = {0.90f, 0.54f, 0.14f, 1.0f};

    const std::vector<std::array<float, 2>> letterIOutline = {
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
    appendPolyline(vertices, letterIOutline, true, kLetterZ, -0.50f, 0.50f, kTopGold, kBottomGold);

    // Letter "V" with 3 vertices and 2 edges; bottom apex is chosen vertex A(V)
    const std::vector<std::array<float, 2>> letterVPoints = {
        {0.61f, -0.50f},
        {kVertexAVLayout[0], kVertexAVLayout[1]},
        {0.95f, -0.50f}
    };
    appendPolyline(vertices, letterVPoints, false, kLetterZ, -0.50f, 0.50f, kTopGold, kBottomGold);

    // Diamond marker highlighting chosen vertex A(V) (8 vertices = 4 line segments)
    constexpr float kMarkerR = 0.035f;
    constexpr std::array<float, 4> kMarkerColor = {0.20f, 0.95f, 1.00f, 1.0f};
    const std::vector<std::array<float, 2>> markerLoop = {
        {kVertexAVLayout[0],            kVertexAVLayout[1] - kMarkerR},
        {kVertexAVLayout[0] + kMarkerR, kVertexAVLayout[1]},
        {kVertexAVLayout[0],            kVertexAVLayout[1] + kMarkerR},
        {kVertexAVLayout[0] - kMarkerR, kVertexAVLayout[1]}
    };
    appendPolyline(vertices, markerLoop, true, kLetterZ, -0.50f, 0.50f, kMarkerColor, kMarkerColor);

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

struct WindowEvents {
    bool quit = false;
    bool toggleAutoRotate = false;
    bool resetCamera = false;
    float yawDelta = 0.0f;
    float pitchDelta = 0.0f;
    float zoomSteps = 0.0f;
};

class XcbWindow {
public:
    xcb_connection_t* connection = nullptr;
    xcb_window_t window = XCB_NONE;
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

        loadKeymap(setup);

        window = xcb_generate_id(connection);
        const uint32_t valueMask = XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK;
        const uint32_t valueList[2] = {
            screen->black_pixel,
            XCB_EVENT_MASK_EXPOSURE |
            XCB_EVENT_MASK_KEY_PRESS |
            XCB_EVENT_MASK_BUTTON_PRESS |
            XCB_EVENT_MASK_BUTTON_RELEASE |
            XCB_EVENT_MASK_POINTER_MOTION |
            XCB_EVENT_MASK_STRUCTURE_NOTIFY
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

        setTitle(title);

        wmProtocolsAtom_ = internAtom("WM_PROTOCOLS");
        wmDeleteWindowAtom_ = internAtom("WM_DELETE_WINDOW");
        if (wmProtocolsAtom_ != XCB_ATOM_NONE && wmDeleteWindowAtom_ != XCB_ATOM_NONE) {
            xcb_change_property(
                connection,
                XCB_PROP_MODE_REPLACE,
                window,
                wmProtocolsAtom_,
                XCB_ATOM_ATOM,
                32,
                1,
                &wmDeleteWindowAtom_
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

    void setTitle(const std::string& title) const {
        if (!connection || window == XCB_NONE) {
            return;
        }
        xcb_change_property(
            connection,
            XCB_PROP_MODE_REPLACE,
            window,
            XCB_ATOM_WM_NAME,
            XCB_ATOM_STRING,
            8,
            static_cast<uint32_t>(title.size()),
            title.c_str()
        );
        xcb_flush(connection);
    }

    WindowEvents pollEvents() {
        WindowEvents events;
        while (xcb_generic_event_t* event = xcb_poll_for_event(connection)) {
            handleEvent(event, events);
            std::free(event);
        }
        if (xcb_connection_has_error(connection)) {
            shouldClose = true;
            events.quit = true;
        }
        return events;
    }

    WindowEvents waitEvents() {
        WindowEvents events;
        xcb_generic_event_t* event = xcb_wait_for_event(connection);
        if (!event) {
            shouldClose = true;
            events.quit = true;
            return events;
        }
        handleEvent(event, events);
        std::free(event);
        const WindowEvents more = pollEvents();
        events.quit = events.quit || more.quit;
        events.toggleAutoRotate = events.toggleAutoRotate || more.toggleAutoRotate;
        events.resetCamera = events.resetCamera || more.resetCamera;
        events.yawDelta += more.yawDelta;
        events.pitchDelta += more.pitchDelta;
        events.zoomSteps += more.zoomSteps;
        return events;
    }

private:
    xcb_atom_t wmProtocolsAtom_ = XCB_ATOM_NONE;
    xcb_atom_t wmDeleteWindowAtom_ = XCB_ATOM_NONE;
    xcb_keycode_t minKeycode_ = 0;
    uint8_t keysymsPerKeycode_ = 0;
    std::vector<xcb_keysym_t> keysyms_;
    bool dragging_ = false;
    int16_t lastMouseX_ = 0;
    int16_t lastMouseY_ = 0;

    void loadKeymap(const xcb_setup_t* setup) {
        minKeycode_ = setup->min_keycode;
        const uint8_t keycodeCount = static_cast<uint8_t>(setup->max_keycode - setup->min_keycode + 1);
        const xcb_get_keyboard_mapping_cookie_t cookie =
            xcb_get_keyboard_mapping(connection, minKeycode_, keycodeCount);
        xcb_get_keyboard_mapping_reply_t* reply =
            xcb_get_keyboard_mapping_reply(connection, cookie, nullptr);
        if (!reply) {
            return;
        }
        keysymsPerKeycode_ = reply->keysyms_per_keycode;
        const xcb_keysym_t* raw = xcb_get_keyboard_mapping_keysyms(reply);
        const int total = xcb_get_keyboard_mapping_keysyms_length(reply);
        keysyms_.assign(raw, raw + total);
        std::free(reply);
    }

    xcb_keysym_t lookupKeysym(xcb_keycode_t keycode) const {
        if (keysymsPerKeycode_ == 0 || keycode < minKeycode_) {
            return 0;
        }
        const std::size_t index =
            static_cast<std::size_t>(keycode - minKeycode_) * keysymsPerKeycode_;
        if (index >= keysyms_.size()) {
            return 0;
        }
        return keysyms_[index];
    }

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

    void handleEvent(const xcb_generic_event_t* event, WindowEvents& out) {
        const uint8_t responseType = event->response_type & ~0x80u;
        switch (responseType) {
            case XCB_CLIENT_MESSAGE: {
                const auto* cm = reinterpret_cast<const xcb_client_message_event_t*>(event);
                if (cm->data.data32[0] == wmDeleteWindowAtom_) {
                    shouldClose = true;
                    out.quit = true;
                }
                break;
            }
            case XCB_DESTROY_NOTIFY: {
                shouldClose = true;
                out.quit = true;
                break;
            }
            case XCB_KEY_PRESS: {
                const auto* kp = reinterpret_cast<const xcb_key_press_event_t*>(event);
                const xcb_keysym_t sym = lookupKeysym(kp->detail);
                constexpr float kOrbitStep = 0.08f;
                if (sym == kX11KeyEscape || kp->detail == kEscapeKeycode) {
                    shouldClose = true;
                    out.quit = true;
                } else if (sym == kX11KeyLeft || sym == kX11KeyA || sym == kX11KeyAUpper) {
                    out.yawDelta -= kOrbitStep;
                } else if (sym == kX11KeyRight || sym == kX11KeyD || sym == kX11KeyDUpper) {
                    out.yawDelta += kOrbitStep;
                } else if (sym == kX11KeyUp || sym == kX11KeyW || sym == kX11KeyWUpper) {
                    out.pitchDelta += kOrbitStep;
                } else if (sym == kX11KeyDown || sym == kX11KeyS || sym == kX11KeySUpper) {
                    out.pitchDelta -= kOrbitStep;
                } else if (sym == kX11KeyPlus || sym == kX11KeyEqual ||
                           sym == kX11KeyKpAdd || sym == kX11KeyPageUp) {
                    out.zoomSteps += 1.0f;
                } else if (sym == kX11KeyMinus || sym == kX11KeyKpSubtract ||
                           sym == kX11KeyPageDown) {
                    out.zoomSteps -= 1.0f;
                } else if (sym == kX11KeyR || sym == kX11KeyRUpper) {
                    out.resetCamera = true;
                } else if (sym == kX11KeySpace) {
                    out.toggleAutoRotate = true;
                }
                break;
            }
            case XCB_BUTTON_PRESS: {
                const auto* bp = reinterpret_cast<const xcb_button_press_event_t*>(event);
                if (bp->detail == 1) {
                    dragging_ = true;
                    lastMouseX_ = bp->event_x;
                    lastMouseY_ = bp->event_y;
                } else if (bp->detail == 4) {
                    out.zoomSteps += 1.0f;
                } else if (bp->detail == 5) {
                    out.zoomSteps -= 1.0f;
                }
                break;
            }
            case XCB_BUTTON_RELEASE: {
                const auto* br = reinterpret_cast<const xcb_button_release_event_t*>(event);
                if (br->detail == 1) {
                    dragging_ = false;
                }
                break;
            }
            case XCB_MOTION_NOTIFY: {
                const auto* mn = reinterpret_cast<const xcb_motion_notify_event_t*>(event);
                if (dragging_) {
                    constexpr float kMouseSensitivity = 0.008f;
                    const int dx = mn->event_x - lastMouseX_;
                    const int dy = mn->event_y - lastMouseY_;
                    lastMouseX_ = mn->event_x;
                    lastMouseY_ = mn->event_y;
                    out.yawDelta += static_cast<float>(dx) * kMouseSensitivity;
                    out.pitchDelta += static_cast<float>(dy) * kMouseSensitivity;
                }
                break;
            }
            case XCB_CONFIGURE_NOTIFY: {
                const auto* cn = reinterpret_cast<const xcb_configure_notify_event_t*>(event);
                if (cn->width != width || cn->height != height) {
                    width = cn->width;
                    height = cn->height;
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

class HelloOcclusianApp {
public:
    HelloOcclusianApp(bool enableValidation, uint64_t maxFrames, bool wireframe)
        : enableValidation_(enableValidation),
          maxFrames_(maxFrames),
          wireframe_(wireframe),
          window_(kInitialWidth, kInitialHeight, "Vulkan Hello Occlusion (Sem Z-Buffer)") {}

    ~HelloOcclusianApp() {
        cleanup();
    }

    HelloOcclusianApp(const HelloOcclusianApp&) = delete;
    HelloOcclusianApp& operator=(const HelloOcclusianApp&) = delete;

    void run() {
        initVulkan();
        mainLoop();
    }

private:
    bool enableValidation_ = false;
    uint64_t maxFrames_ = 0;
    bool wireframe_ = false;
    bool autoRotate_ = false;
    float cameraYaw_ = kDefaultYaw;
    float cameraPitch_ = kDefaultPitch;
    float cameraDistance_ = kDefaultDistance;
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
        createSwapchain();
        createImageViews();
        createRenderPass();
        createGraphicsPipelines();
        createFramebuffers();
        createVertexBuffer();
        createCommandPool();
        createCommandBuffers();
        createSyncObjects();
    }

    Mat4 computeModelMatrix() const {
        // Map layout (Y-down, Z in [0.2, 0.6]) to right-handed world space centered at Z=0.
        Mat4 model{};
        model.m[0] = 1.0f;
        model.m[5] = -1.0f;
        model.m[10] = -1.0f;
        model.m[14] = 0.4f;
        model.m[15] = 1.0f;
        return model;
    }

    Mat4 computeViewMatrix() const {
        const float cosPitch = std::cos(cameraPitch_);
        const Vec3 eye{
            cameraDistance_ * cosPitch * std::sin(cameraYaw_),
            cameraDistance_ * std::sin(cameraPitch_),
            cameraDistance_ * cosPitch * std::cos(cameraYaw_)
        };
        return makeLookAt(eye, {0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
    }

    Mat4 computeMvpMatrix() const {
        const float aspect = (swapchainExtent_.height > 0)
            ? static_cast<float>(swapchainExtent_.width) / static_cast<float>(swapchainExtent_.height)
            : 1.0f;
        const Mat4 model = computeModelMatrix();
        const Mat4 view = computeViewMatrix();
        const Mat4 proj = makePerspectiveVulkan(45.0f * (kPi / 180.0f), aspect, 0.1f, 30.0f);
        return multiply(proj, multiply(view, model));
    }

    // Signed distance from A(V) to the triangle plane in view space, oriented toward the camera.
    // > 0 means A(V) is on the camera side (in front of the triangle plane); < 0 means behind.
    float computeVertexAVSignedDistanceToTriangle() const {
        const Mat4 modelView = multiply(computeViewMatrix(), computeModelMatrix());

        const Vec3 t0 = transformPoint(modelView, {kTriangleLayout[0][0], kTriangleLayout[0][1], kTriangleLayout[0][2]});
        const Vec3 t1 = transformPoint(modelView, {kTriangleLayout[1][0], kTriangleLayout[1][1], kTriangleLayout[1][2]});
        const Vec3 t2 = transformPoint(modelView, {kTriangleLayout[2][0], kTriangleLayout[2][1], kTriangleLayout[2][2]});
        const Vec3 av = transformPoint(modelView, {kVertexAVLayout[0], kVertexAVLayout[1], kVertexAVLayout[2]});

        Vec3 normal = normalize(cross(t1 - t0, t2 - t0));
        // Camera is at origin in view space; orient normal toward camera (-t0).
        if (dot(normal, Vec3{-t0.x, -t0.y, -t0.z}) < 0.0f) {
            normal = {-normal.x, -normal.y, -normal.z};
        }
        return dot(normal, av - t0);
    }

    void reportVertexAVPosition(bool printToStdout) const {
        const float signedDist = computeVertexAVSignedDistanceToTriangle();
        constexpr float kPlaneEps = 1e-4f;
        const char* relation =
            (signedDist > kPlaneEps) ? "NA FRENTE do triangulo"
            : (signedDist < -kPlaneEps) ? "ATRAS do triangulo"
            : "NO PLANO do triangulo";

        std::ostringstream title;
        title << "Vulkan Hello Occlusion (Sem Z-Buffer) | A(V) " << relation;
        window_.setTitle(title.str());

        if (printToStdout) {
            std::cout << std::fixed << std::setprecision(2)
                      << "A(V) esta " << relation
                      << " (dist=" << std::setprecision(3) << signedDist
                      << ", yaw=" << std::setprecision(2) << (cameraYaw_ * 180.0f / kPi) << " deg"
                      << ", pitch=" << (cameraPitch_ * 180.0f / kPi) << " deg"
                      << ", zoom=" << cameraDistance_ << ")\n";
        }
    }

    void mainLoop() {
        uint64_t renderedFrames = 0;
        auto lastTime = std::chrono::steady_clock::now();
        auto lastAutoPrint = lastTime;

        std::cout << "Sem Z-buffer. Vertice escolhido A(V) = ("
                  << kVertexAVLayout[0] << ", " << kVertexAVLayout[1] << ", " << kVertexAVLayout[2] << ")\n";
        reportVertexAVPosition(true);

        while (!window_.shouldClose) {
            const auto now = std::chrono::steady_clock::now();
            const float dt = std::chrono::duration<float>(now - lastTime).count();
            lastTime = now;

            const WindowEvents events = window_.pollEvents();
            if (events.quit || window_.shouldClose) {
                break;
            }
            const bool manualViewChanged = applyEvents(events);

            bool autoRotated = false;
            if (autoRotate_) {
                cameraYaw_ += 0.55f * std::min(dt, 0.1f);
                autoRotated = true;
            }

            if (manualViewChanged) {
                reportVertexAVPosition(true);
            } else if (autoRotated &&
                       std::chrono::duration<float>(now - lastAutoPrint).count() >= 0.20f) {
                reportVertexAVPosition(true);
                lastAutoPrint = now;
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

    bool applyEvents(const WindowEvents& events) {
        bool changed = false;
        if (events.toggleAutoRotate) {
            autoRotate_ = !autoRotate_;
        }
        if (events.resetCamera) {
            cameraYaw_ = kDefaultYaw;
            cameraPitch_ = kDefaultPitch;
            cameraDistance_ = kDefaultDistance;
            changed = true;
        }
        if (events.yawDelta != 0.0f || events.pitchDelta != 0.0f) {
            cameraYaw_ += events.yawDelta;
            cameraPitch_ = std::clamp(cameraPitch_ + events.pitchDelta, -1.50f, 1.50f);
            changed = true;
        }
        if (events.zoomSteps != 0.0f) {
            cameraDistance_ = std::clamp(
                cameraDistance_ * std::pow(0.90f, events.zoomSteps),
                kMinDistance,
                kMaxDistance
            );
            changed = true;
        }
        return changed;
    }

    void cleanupSwapchain() {
        if (!device_) {
            return;
        }
        for (vk::Framebuffer framebuffer : swapchainFramebuffers_) {
            device_.destroyFramebuffer(framebuffer);
        }
        swapchainFramebuffers_.clear();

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
        vk::ApplicationInfo appInfo("HelloOcclusian", 1, "CG-IPRJ", 1, VK_API_VERSION_1_0);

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

    void createRenderPass() {
        // Color-only render pass: no Z-buffer attachment.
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

        vk::AttachmentReference colorAttachmentRef(0, vk::ImageLayout::eColorAttachmentOptimal);

        vk::SubpassDescription subpass(
            {},
            vk::PipelineBindPoint::eGraphics,
            0, nullptr,
            1, &colorAttachmentRef
        );

        vk::SubpassDependency dependency(
            VK_SUBPASS_EXTERNAL,
            0,
            vk::PipelineStageFlagBits::eColorAttachmentOutput,
            vk::PipelineStageFlagBits::eColorAttachmentOutput,
            {},
            vk::AccessFlagBits::eColorAttachmentWrite
        );

        vk::RenderPassCreateInfo renderPassInfo(
            {},
            1, &colorAttachment,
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
        bool enableBlend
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
            vk::CullModeFlagBits::eNone,
            vk::FrontFace::eClockwise,
            VK_FALSE,
            0.0f, 0.0f, 0.0f,
            1.0f
        );

        vk::PipelineMultisampleStateCreateInfo multisampling(
            {}, vk::SampleCountFlagBits::e1, VK_FALSE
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
            nullptr, // No depth/stencil state (Z-buffer disabled)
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
#ifdef HELLO_OCCLUSIAN_VERT_SPV_PATH
        const char* vertFallback = HELLO_OCCLUSIAN_VERT_SPV_PATH;
#else
        const char* vertFallback = nullptr;
#endif
#ifdef HELLO_OCCLUSIAN_FRAG_SPV_PATH
        const char* fragFallback = HELLO_OCCLUSIAN_FRAG_SPV_PATH;
#else
        const char* fragFallback = nullptr;
#endif

        const std::vector<char> vertCode =
            loadShaderSpirv("hello-occlusian.vert.spv", vertFallback);
        const std::vector<char> fragCode =
            loadShaderSpirv("hello-occlusian.frag.spv", fragFallback);

        vk::ShaderModule vertModule = createShaderModule(vertCode);
        vk::ShaderModule fragModule = createShaderModule(fragCode);

        try {
            const std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStages = {{
                {{}, vk::ShaderStageFlagBits::eVertex, vertModule, "main"},
                {{}, vk::ShaderStageFlagBits::eFragment, fragModule, "main"}
            }};

            vk::PushConstantRange pushConstantRange(
                vk::ShaderStageFlagBits::eVertex,
                0,
                sizeof(PushConstants)
            );
            vk::PipelineLayoutCreateInfo layoutInfo({}, 0, nullptr, 1, &pushConstantRange);
            pipelineLayout_ = device_.createPipelineLayout(layoutInfo);

            trianglePipeline_ = buildGraphicsPipeline(
                shaderStages,
                vk::PrimitiveTopology::eTriangleList,
                wireframe_ ? vk::PolygonMode::eLine : vk::PolygonMode::eFill,
                true
            );
            letterPipeline_ = buildGraphicsPipeline(
                shaderStages,
                vk::PrimitiveTopology::eLineList,
                vk::PolygonMode::eFill,
                false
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
            vk::FramebufferCreateInfo framebufferInfo(
                {},
                renderPass_,
                1,
                &view,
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
            const WindowEvents events = window_.waitEvents();
            if (applyEvents(events)) {
                reportVertexAVPosition(true);
            }
        }
        if (window_.shouldClose) {
            return;
        }

        device_.waitIdle();
        cleanupSwapchain();
        createSwapchain();
        createImageViews();
        createFramebuffers();
        createPerImageSyncObjects();
    }

    void recordCommandBuffer(vk::CommandBuffer cmd, uint32_t imageIndex) const {
        cmd.begin(vk::CommandBufferBeginInfo{});

        const vk::ClearValue clearColor =
            vk::ClearColorValue(std::array<float, 4>{0.08f, 0.09f, 0.12f, 1.0f});
        vk::RenderPassBeginInfo renderPassInfo(
            renderPass_,
            swapchainFramebuffers_[imageIndex],
            vk::Rect2D({0, 0}, swapchainExtent_),
            1,
            &clearColor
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

        const PushConstants pc{computeMvpMatrix().m};
        cmd.pushConstants(
            pipelineLayout_,
            vk::ShaderStageFlagBits::eVertex,
            0,
            static_cast<uint32_t>(sizeof(PushConstants)),
            &pc
        );

        const vk::DeviceSize offset = 0;
        cmd.bindVertexBuffers(0, 1, &vertexBuffer_, &offset);

        // Painter's algorithm without Z-buffer: draw the farther layer first, closer layer second.
        const bool vertexAVInFront = (computeVertexAVSignedDistanceToTriangle() > 0.0f);
        auto drawLettersAndMarker = [&]() {
            cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, letterPipeline_);
            cmd.draw(kLetterVertexCount + kMarkerVertexCount, 1, kTriangleVertexCount, 0);
        };
        auto drawTriangle = [&]() {
            cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, trianglePipeline_);
            cmd.draw(kTriangleVertexCount, 1, 0, 0);
        };

        if (vertexAVInFront) {
            drawTriangle();
            drawLettersAndMarker();
        } else {
            drawLettersAndMarker();
            drawTriangle();
        }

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
                      << " [--frames N] [--wireframe | --fill] [--validate | --no-validate]\n"
                      << "Controls:\n"
                      << "  Mouse drag / Arrows / WASD : Rotate 3D\n"
                      << "  Scroll / + / - / PgUp/PgDn : Zoom 3D\n"
                      << "  Space                      : Toggle auto-rotation\n"
                      << "  R                          : Reset camera\n"
                      << "  Esc                        : Quit\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    try {
        HelloOcclusianApp app(enableValidation, maxFrames, wireframe);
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
