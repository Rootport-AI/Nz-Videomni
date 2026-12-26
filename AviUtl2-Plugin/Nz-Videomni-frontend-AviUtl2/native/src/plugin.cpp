//----------------------------------------------------------------------------------
//  Nz-Videomni - AviUtl2 general-purpose (.aux2) plugin.
//
//  A dockable window client that hosts a WebView2 control. The Web UI is the
//  single-file build embedded in this DLL (or, only when none is embedded, the
//  "webui" folder next to it). It is served through the virtual host
//  https://app.nzvideomni.local/index.html, and talks to native code over a
//  postMessage-based JSON-RPC bridge (the contract is Docs/BRIDGE_CONTRACT.md).
//
//  If WebView2 cannot start (runtime missing) or no Web UI is found,
//  a STATIC fallback label shows the error and the plugin stays alive.
//
//  NOTE: This translation unit is intentionally ASCII-only (including all
//  comments) so it compiles cleanly regardless of the compiler's default
//  code page, while the Shift-JIS SDK headers are parsed under that same
//  default code page (no /utf-8 is used - see CMakeLists.txt).
//----------------------------------------------------------------------------------
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <commctrl.h>

#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "plugin2.h"  // COMMON_PLUGIN_TABLE, HOST_APP_TABLE, EDIT_HANDLE, EDIT_SECTION
#include "logger2.h"  // LOG_HANDLE
#include "config2.h"  // CONFIG_HANDLE

#include "json.hpp"        // nlohmann::json (build the timeline.menuInvoked event)
#include "bridge.h"
#include "bridge_core.h"   // SelectionSnapshot, SelectionItem, MakeSelectionResult
#include "log.h"
#include "strconv.h"       // Utf8ToWide / WideToUtf8
#include "webview_host.h"

//---------------------------------------------------------------------
//  Constants
//---------------------------------------------------------------------
#define NZVIDEOMNI_WINDOW_NAME L"Nz-Videomni"

namespace {

constexpr int IDC_STATUS_LABEL = 1002;

// Posted (from an HTTP worker thread) to marshal a finished async RPC response
// onto the UI thread. lparam is a heap-allocated std::string* to be freed here.
constexpr UINT WM_NZVIDEOMNI_POST_RESPONSE = WM_APP + 17;

// Host-provided handles (retained for the lifetime of the plugin).
EDIT_HANDLE*   g_edit_handle = nullptr;
LOG_HANDLE*    g_logger      = nullptr;
CONFIG_HANDLE* g_config      = nullptr;

// Child controls / hosted components.
HWND                g_status_label = nullptr;  // fallback error/status label
// Plugin top-level window, retained so the non-capturing timeline menu / project
// callbacks (plain function pointers, no captures allowed) can PostMessage a
// native-initiated event onto the UI thread the same way async RPC replies do.
HWND                g_plugin_hwnd = nullptr;
nzvideomni::Bridge       g_bridge;
nzvideomni::WebViewHost  g_webview_host;

// Backing storage for translated menu labels passed to
// register_object_menu_param / register_layer_menu_param. The host does
// NOT copy the LPCWSTR it is given (it keeps the raw pointer and reads it
// back later when the menu is actually shown), so each translated label must
// live for the plugin's lifetime. std::deque is used (not std::vector)
// because push_back on a deque never reallocates/moves existing elements, so
// pointers handed out by earlier push_back calls (across the object- and
// layer-menu registration passes) stay valid.
std::deque<std::wstring> g_menu_label_storage;

// Translate a static UI string through CONFIG_HANDLE::translate (contract v4
// Language files, see Language/*.NzVideomni.aul2). Falls back to the original
// English text when no config handle is available yet or the host returns
// null, matching translate()'s own "undefined key" behaviour.
std::wstring Translate(LPCWSTR text) {
    if (g_config != nullptr && g_config->translate != nullptr) {
        LPCWSTR translated = g_config->translate(g_config, text);
        if (translated != nullptr) {
            return std::wstring(translated);
        }
    }
    return std::wstring(text);
}

//---------------------------------------------------------------------
//  General-purpose plugin table returned to the host.
//---------------------------------------------------------------------
COMMON_PLUGIN_TABLE g_common_plugin_table = {
    L"Nz-Videomni",                                                      // plugin name
    L"LTX 2.3 video generation frontend (1.0.0)",                // plugin information
};

// Apply the current client rect to the fallback label and the WebView2
// controller. Shared by WM_SIZE and WM_WINDOWPOSCHANGED so the panel keeps
// following the parent's client area even when the host resizes/docks it
// without sending WM_SIZE (e.g. some panel-visibility transitions).
void ApplyClientBounds(HWND hwnd) {
    RECT rc = {};
    ::GetClientRect(hwnd, &rc);
    if (g_status_label != nullptr) {
        ::MoveWindow(g_status_label, 0, 0, rc.right, rc.bottom, TRUE);
    }
    g_webview_host.Resize(rc);
}

//---------------------------------------------------------------------
//  Window procedure.
//---------------------------------------------------------------------
LRESULT CALLBACK WndProc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
    switch (message) {
        case WM_SIZE: {
            ApplyClientBounds(hwnd);
            return 0;
        }
        case WM_WINDOWPOSCHANGED: {
            ApplyClientBounds(hwnd);
            // Fall through to DefWindowProc (not `return 0`) so the default
            // handling that derives WM_SIZE / WM_MOVE from this message is
            // not suppressed.
            break;
        }
        case WM_NZVIDEOMNI_POST_RESPONSE: {
            // Take ownership of the response string posted by a worker thread and
            // deliver it to the page on this (UI) thread.
            std::unique_ptr<std::string> payload(
                reinterpret_cast<std::string*>(lparam));
            if (payload != nullptr) {
                g_webview_host.PostJson(*payload);
            }
            return 0;
        }
        case WM_DESTROY:
            g_bridge.Shutdown();
            g_webview_host.Shutdown();
            break;
        default:
            break;
    }
    return ::DefWindowProcW(hwnd, message, wparam, lparam);
}

//---------------------------------------------------------------------
//  Contract v5: timeline context-menu + project-load wiring.
//
//  These are pure ADDITIONS to the existing window-client / captureFrame /
//  insertMedia / backend plumbing above - none of that is changed. The menu and
//  project-load callbacks must be non-capturing plain function pointers (the
//  host stores the address), so they route everything through file-scope
//  globals and helpers rather than lambdas with state.
//---------------------------------------------------------------------

// Marshal a native-initiated JSON message (an event here, but any UTF-8 JSON)
// onto the UI thread and hand it to the page, reusing the exact
// WM_NZVIDEOMNI_POST_RESPONSE path the async RPC responses already use
// (WndProc -> WebViewHost::PostJson). Safe to call from any thread; delivery is
// deferred to the UI message queue, so it never re-enters WebView2 while the
// host is still processing the menu click. No-op before the window exists; if
// WebView2 is not ready yet, PostJson itself is a documented no-op.
void PostJsonToPage(std::string json_utf8) {
    if (g_plugin_hwnd == nullptr) {
        return;
    }
    auto* payload = new std::string(std::move(json_utf8));
    if (!::PostMessageW(g_plugin_hwnd, WM_NZVIDEOMNI_POST_RESPONSE, 0,
                        reinterpret_cast<LPARAM>(payload))) {
        delete payload;
    }
}

// Fill a SelectionSnapshot from a live EDIT_SECTION the same way the bridge's
// timeline.getSelection provider does (GetSelectionEditProc in bridge.cpp),
// EXCEPT it does not parse media file paths out of the object alias: that step
// needs bridge.cpp's private ExtractMediaFilePath plus the Japanese
// effect-name byte tables, deliberately NOT duplicated in this ASCII-only
// translation unit. has_file_path therefore stays false (serialized as
// filePath:null); the WebUI calls timeline.getSelection to obtain authoritative
// media paths when a flow needs them. Everything done here is a cheap
// read-only snapshot - no HTTP / render / encode - so it is safe to run inside a
// menu callback per the SDK thread rules.
void SnapshotSelection(EDIT_SECTION* edit, nzvideomni::SelectionSnapshot* snap,
                       bool use_mouse_frame) {
    snap->available = true;
    if (edit->info != nullptr) {
        snap->rate = edit->info->rate;
        snap->scale = edit->info->scale;
        snap->sample_rate = edit->info->sample_rate;
        snap->cursor_frame = edit->info->frame;
        snap->cursor_layer = edit->info->layer;
        // Use get_mouse_layer_frame to obtain the right-click position (verified
        // on real hardware 2026-07-19): while a popup menu is up the parent
        // window receives no further WM_MOUSEMOVE, so get_mouse_layer_frame -
        // which reports "the last mouse-move window message" coordinate - stays
        // FROZEN at the right-click point. Confirmed to return the right-click
        // spot even when the mouse is moved far across the menu before a choice
        // is made, so the placeholder lands exactly where the user clicked
        // (EDIT_INFO.frame/layer instead track the RED displayed-frame caret,
        // which is the wrong spot for a right-click insert). On false (or a null
        // function pointer) we fall back to the EDIT_INFO cursor.
        //
        // use_mouse_frame lets the caller keep the RED displayed-frame caret as
        // cursor_frame while still taking the mouse LAYER: the current-frame
        // actions (imageFromCurrentFrame / addCurrentFrameAsKeyframe /
        // currentFrameToClipChain) operate on the frame shown in the preview
        // (EDIT_INFO.frame), not the right-click column, so for them only the
        // layer is snapped to the mouse and cursor_frame stays the caret.
        if (edit->get_mouse_layer_frame != nullptr) {
            int mouse_layer = 0;
            int mouse_frame = 0;
            if (edit->get_mouse_layer_frame(&mouse_layer, &mouse_frame)) {
                snap->cursor_layer = mouse_layer;
                if (use_mouse_frame) {
                    snap->cursor_frame = mouse_frame;
                }
            }
        }
        if (edit->info->select_range_start >= 0 && edit->info->select_range_end >= 0) {
            snap->has_range = true;
            snap->range_start = edit->info->select_range_start;
            snap->range_end = edit->info->select_range_end;
        }
    }
    OBJECT_HANDLE focus =
        edit->get_focus_object != nullptr ? edit->get_focus_object() : nullptr;
    std::vector<OBJECT_HANDLE> objects;
    if (focus != nullptr) {
        objects.push_back(focus);
    } else if (edit->get_selected_object_num != nullptr &&
               edit->get_selected_object != nullptr) {
        const int n = edit->get_selected_object_num();
        for (int i = 0; i < n; ++i) {
            OBJECT_HANDLE o = edit->get_selected_object(i);
            if (o != nullptr) objects.push_back(o);
        }
    }
    for (OBJECT_HANDLE o : objects) {
        nzvideomni::SelectionItem item;
        if (edit->get_object_layer_frame != nullptr) {
            const OBJECT_LAYER_FRAME lf = edit->get_object_layer_frame(o);
            item.layer = lf.layer;
            item.frame_start = lf.start;
            item.frame_end = lf.end;
        }
        if (edit->get_object_name != nullptr) {
            const wchar_t* nm = edit->get_object_name(o);  // valid during callback
            if (nm != nullptr && nm[0] != L'\0') {
                item.has_object_name = true;
                item.object_name = nzvideomni::WideToUtf8(nm);  // copy immediately
            }
        }
        snap->selected.push_back(std::move(item));
    }
}

// Build and push the timeline.menuInvoked event (contract v5, see
// webui/src/bridge/types.ts). `action` is a stable ASCII identifier for the
// invoked command; `selection` is serialized through the shared public
// MakeSelectionResult() so its JSON shape can never drift from
// timeline.getSelection. Never throws into the host callback.
void EmitMenuInvoked(const char* action, EDIT_SECTION* edit) {
    try {
        nzvideomni::SelectionSnapshot snap;
        if (edit != nullptr) {
            // The current-frame (camera) actions operate on the RED
            // displayed-frame caret (EDIT_INFO.frame), not the right-click
            // column, so they freeze cursor_frame to the caret (mouse LAYER is
            // still used). All other items keep the historical right-click frame.
            const std::string a(action);
            const bool use_mouse_frame =
                !(a == "imageFromCurrentFrame" ||
                  a == "addCurrentFrameAsKeyframe" ||
                  a == "currentFrameToClipChain");
            SnapshotSelection(edit, &snap, use_mouse_frame);
        }
        nzvideomni::json_t data;
        data["action"] = action;
        data["selection"] = nzvideomni::MakeSelectionResult(snap);
        nzvideomni::json_t ev;
        ev["event"] = "timeline.menuInvoked";
        ev["data"] = std::move(data);
        PostJsonToPage(ev.dump());
        nzvideomni::LogInfo(std::wstring(L"timeline.menuInvoked pushed: action=") +
                       nzvideomni::Utf8ToWide(action));
    } catch (...) {
        // A C++ catch (not SEH) so object unwinding is allowed here (no C2712);
        // nothing may propagate out of a host-invoked plain callback.
        nzvideomni::LogError(L"EmitMenuInvoked failed (exception swallowed)");
    }
}

// --- Non-capturing menu callback (a plain function pointer for the host). ----
// Every menu item does the SAME lightweight thing: snapshot the selection and
// post a timeline.menuInvoked event carrying its own stable `action` id. No HTTP /
// render / encode is started here (SDK thread rules forbid heavy work in these
// callbacks); the WebUI turns the action + selection into a flow.
//
// The items are registered through register_object_menu_param /
// register_layer_menu_param (see plugin2.h): one shared callback plus a per-item
// void* param, so they all register in a loop.
// IMPORTANT SDK DETAIL: the _param callback signature is void(void* param) and,
// per plugin2.h, the host invokes it WITHOUT entering an edit section (the
// Shift-JIS comment there states it calls back "without an edit section",
// passing only the param). The shared callback therefore enters one itself via
// EDIT_HANDLE::call_edit_section_param -- the same cheap read-only pattern
// timeline.getSelection already uses.
//
// REALDEVICE-VERIFY: object/layer menu callbacks fire on the main (UI) thread
// with a live/obtainable EDIT_SECTION, and the selection getters used in
// SnapshotSelection are valid there.

// POD context handed through call_edit_section_param (POD so it is safe even
// under an SEH wrapper; see C2712 note in EmitMenuInvoked).
struct MenuEmitContext {
    const char* action;
};

// Runs INSIDE an edit section that OnMenuInvokedParam enters on our behalf; the
// live EDIT_SECTION is finally available here so we can snapshot + emit.
void MenuEmitEditProc(void* param, EDIT_SECTION* edit) {
    const MenuEmitContext* ctx = static_cast<const MenuEmitContext*>(param);
    EmitMenuInvoked(ctx->action, edit);
}

// Shared _param menu callback for BOTH object and layer menus (behaviour is
// identical: snapshot + emit the action). `param` is the action id C-string we
// passed to register_*_menu_param (a string literal, static storage). Because
// the host does not give param callbacks an edit section, we enter one via
// call_edit_section_param. If no edit handle is available (or the host declines
// to run the section) we still deliver the action with an empty selection so the
// WebUI can react (it can re-query timeline.getSelection).
// REALDEVICE-VERIFY: register_*_menu_param is populated by beta52 AND a nested
// call_edit_section_param from within a menu-param callback is permitted / runs
// synchronously on the UI thread.
void OnMenuInvokedParam(void* param) {
    const char* action = static_cast<const char*>(param);
    MenuEmitContext ctx{action};
    if (g_edit_handle != nullptr && g_edit_handle->call_edit_section_param != nullptr) {
        if (g_edit_handle->call_edit_section_param(&ctx, &MenuEmitEditProc)) {
            return;
        }
        nzvideomni::LogWarn(L"menu-param: call_edit_section_param did not run; "
                       L"emitting action with an empty selection");
    }
    EmitMenuInvoked(action, nullptr);
}

// A registerable timeline menu item: ASCII display key (run through Translate()
// into the Language/*.NzVideomni.aul2 label) and the stable ASCII action id
// emitted to the WebUI. What each action does is documented where it is routed,
// in webui/src/timeline/menuRouting.ts. The display key keeps this translation
// unit ASCII-only (see file header).
struct TimelineMenuItem {
    const wchar_t* name_key;
    const char*    action;
};

// HIERARCHY: each '\' in a name opens a submenu one level deeper. Rows that share
// a parent must spell the parent part identically, both in name_key and in the
// Language/*.NzVideomni.aul2 files: one differing character shows up as a second
// parent. webui/src/timeline/menuLabels.test.ts checks both tables against both
// files.
//
// ORDER: the host lists the items in array order, so the array IS the menu order
// (see Docs/BRIDGE_CONTRACT.md section 4.14). The object menu is grouped by the
// kind of the selected object. endWithThis takes a video or an image, so it has a
// row under each. inpaintVideo acts on a video, so it sits with the Video entries
// and not beside inpaintPartialFilter.
//
// EMOJI: written as universal-character-name escapes, because a non-ASCII byte
// anywhere in this file, comments included, raises MSVC C4819. The second level
// repeats its parent's emoji (the Inpainting mask alone has its own); the third
// ("To Clip N") has none.
// Codepoints (all pre-2020, safe on older Windows glyph sets): U+1F3AC clapper,
// U+1F5BC framed picture, U+1F3B5 musical note, U+1F4DD memo, U+2B07 down arrow
// (quick-insert), U+1F3AF direct hit (partial filter), U+1F58C paintbrush
// (Inpainting), U+2728 sparkles, U+1F4F7 camera.
const TimelineMenuItem kObjectMenuItems[] = {
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Continue this video (v2v)",                              "extendVideo" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Make a video that ends with this video (LTX)",           "endWithThis" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Single: add to references (LTX / H3)",                   "referenceVideo" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Chained: add to references (H3)\\To Clip 1",             "videoRefToClip1" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Chained: add to references (H3)\\To Clip 2",             "videoRefToClip2" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Chained: add to references (H3)\\To Clip 3",             "videoRefToClip3" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Chained: add to references (H3)\\To Clip 4",             "videoRefToClip4" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Chained: add to references (H3)\\To Clip 5",             "videoRefToClip5" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Chained: add to references (H3)\\To Clip 6",             "videoRefToClip6" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Chained: use as the long IC-LoRA reference (LTX)",       "referenceVideoChain" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Redo the selected range (Retake)",                       "retakeRange" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Expand the canvas (Outpainting)",                        "outpaintVideo" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Inpaint this video",                                     "inpaintVideo" },
    { L"Nz-Videomni\\\U0001F3AC Video\\\U0001F3AC Make an alpha matte (Alpha Gen) (LTX 2.5)",              "alphaGenVideo" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Single: generate a video from this image (i2v)",         "imageToVideo" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Single: add as a keyframe",                              "addImageKeyframe" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Single: add to references (H3)",                         "referenceImage" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add as a keyframe\\To Clip 1",                  "imageToClip1" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add as a keyframe\\To Clip 2",                  "imageToClip2" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add as a keyframe\\To Clip 3",                  "imageToClip3" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add as a keyframe\\To Clip 4",                  "imageToClip4" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add as a keyframe\\To Clip 5",                  "imageToClip5" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add as a keyframe\\To Clip 6",                  "imageToClip6" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add to references (H3)\\To Clip 1",             "imageRefToClip1" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add to references (H3)\\To Clip 2",             "imageRefToClip2" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add to references (H3)\\To Clip 3",             "imageRefToClip3" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add to references (H3)\\To Clip 4",             "imageRefToClip4" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add to references (H3)\\To Clip 5",             "imageRefToClip5" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Chained: add to references (H3)\\To Clip 6",             "imageRefToClip6" },
    { L"Nz-Videomni\\\U0001F5BC Image\\\U0001F5BC Make a video that ends with this image (LTX)",           "endWithThis" },
    { L"Nz-Videomni\\\U0001F3B5 Audio (or a video's sound)\\\U0001F3B5 Single: use this audio (LTX / H3)", "audioToVideo" },
    { L"Nz-Videomni\\\U0001F3B5 Audio (or a video's sound)\\\U0001F3B5 Chained: long a2v",                 "audioToLongA2v" },
    { L"Nz-Videomni\\\U0001F3B5 Audio (or a video's sound)\\\U0001F3B5 Chained: add to references (H3)\\To Clip 1", "audioRefToClip1" },
    { L"Nz-Videomni\\\U0001F3B5 Audio (or a video's sound)\\\U0001F3B5 Chained: add to references (H3)\\To Clip 2", "audioRefToClip2" },
    { L"Nz-Videomni\\\U0001F3B5 Audio (or a video's sound)\\\U0001F3B5 Chained: add to references (H3)\\To Clip 3", "audioRefToClip3" },
    { L"Nz-Videomni\\\U0001F3B5 Audio (or a video's sound)\\\U0001F3B5 Chained: add to references (H3)\\To Clip 4", "audioRefToClip4" },
    { L"Nz-Videomni\\\U0001F3B5 Audio (or a video's sound)\\\U0001F3B5 Chained: add to references (H3)\\To Clip 5", "audioRefToClip5" },
    { L"Nz-Videomni\\\U0001F3B5 Audio (or a video's sound)\\\U0001F3B5 Chained: add to references (H3)\\To Clip 6", "audioRefToClip6" },
    { L"Nz-Videomni\\\U0001F4DD Text\\\U0001F4DD Append to the main prompt",                               "appendText" },
    { L"Nz-Videomni\\\U0001F4DD Text\\\U0001F4DD Chained: append to the unique prompt\\To Clip 1",         "textToClip1" },
    { L"Nz-Videomni\\\U0001F4DD Text\\\U0001F4DD Chained: append to the unique prompt\\To Clip 2",         "textToClip2" },
    { L"Nz-Videomni\\\U0001F4DD Text\\\U0001F4DD Chained: append to the unique prompt\\To Clip 3",         "textToClip3" },
    { L"Nz-Videomni\\\U0001F4DD Text\\\U0001F4DD Chained: append to the unique prompt\\To Clip 4",         "textToClip4" },
    { L"Nz-Videomni\\\U0001F4DD Text\\\U0001F4DD Chained: append to the unique prompt\\To Clip 5",         "textToClip5" },
    { L"Nz-Videomni\\\U0001F4DD Text\\\U0001F4DD Chained: append to the unique prompt\\To Clip 6",         "textToClip6" },
    { L"Nz-Videomni\\\U0001F3AF Partial filter\\\U0001F3AF Object tracking",                               "trackObject" },
    { L"Nz-Videomni\\\U0001F3AF Partial filter\\\U0001F58C Use as the Inpainting mask",                    "inpaintPartialFilter" },
    { L"Nz-Videomni\\\U00002B07 Insert this generated result now",                                         "insertProvisionalResult" },
};

const TimelineMenuItem kLayerMenuItems[] = {
    { L"Nz-Videomni\\\U00002728 Insert AI generation here (t2v)",                                    "textToVideoHere" },
    { L"Nz-Videomni\\\U0001F4F7 Generate a video from the current frame (i2v)",                      "imageFromCurrentFrame" },
    { L"Nz-Videomni\\\U0001F4F7 Add the current frame as a keyframe",                                "addCurrentFrameAsKeyframe" },
    { L"Nz-Videomni\\\U0001F4F7 Generate a long video from the current frame (Chained)",             "currentFrameToClipChain" },
    { L"Nz-Videomni\\\U00002B07 Insert the latest generation result here",                           "insertLatestResultHere" },
};

// Register one menu table onto the host: one shared callback, with the action id
// as each item's param. If the host does not expose the entry, the feature still
// works through the WebView2 panel calling timeline.getSelection (the I4 fallback).
// `is_object` selects the object vs layer host entry point (their signatures
// are identical, so this stays a single helper).
void RegisterTimelineMenu(HOST_APP_TABLE* host, const TimelineMenuItem* items,
                          size_t count, bool is_object) {
    void (*const reg_param)(LPCWSTR, void*, void (*)(void*)) =
        is_object ? host->register_object_menu_param : host->register_layer_menu_param;
    const wchar_t* const kind = is_object ? L"object" : L"layer";

    if (reg_param != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            // Stored in g_menu_label_storage (not a local std::wstring): the host
            // keeps the raw LPCWSTR without copying it, so the string must outlive
            // this function call (see g_menu_label_storage's declaration comment).
            g_menu_label_storage.push_back(Translate(items[i].name_key));
            // The action id is a string literal (static storage); the host only
            // reads it back as the param, so dropping const here is safe.
            reg_param(g_menu_label_storage.back().c_str(),
                      const_cast<char*>(items[i].action), &OnMenuInvokedParam);
        }
        nzvideomni::LogInfo(std::wstring(L"register_") + kind + L"_menu_param: registered " +
                       std::to_wstring(count) + L" item(s)");
    } else {
        nzvideomni::LogWarn(std::wstring(L"register_") + kind + L"_menu_param unavailable "
                       L"on this host - using WebView2 panel + timeline.getSelection fallback");
    }
}

// Project-load handler: the host calls this after loading a project (and,
// per the SDK, also at project initialization). We only push a lightweight
// trigger with no payload; the WebUI reacts by calling timeline.scanProvisionals
// to find orphaned provisional placeholder objects and offer to re-generate
// them. Never throws into the host callback.
// REALDEVICE-VERIFY: register_project_load_handler firing timing (project load
// AND initialization), and that no PROJECT_FILE data is needed here.
void OnProjectLoad(PROJECT_FILE* project) {
    (void)project;
    try {
        PostJsonToPage("{\"event\":\"timeline.projectLoaded\",\"data\":{}}");
        nzvideomni::LogInfo(L"timeline.projectLoaded pushed (project load handler)");
    } catch (...) {
        nzvideomni::LogError(L"OnProjectLoad failed (exception swallowed)");
    }
}

} // namespace

//---------------------------------------------------------------------
//  Exported entry points.
//---------------------------------------------------------------------
EXTERN_C __declspec(dllexport) DWORD RequiredVersion() {
    // Same minimum host version as the SDK WindowClient sample.
    return 2003300;
}

EXTERN_C __declspec(dllexport) void InitializeLogger(LOG_HANDLE* handle) {
    g_logger = handle;
    nzvideomni::SetLogHandle(handle);
}

EXTERN_C __declspec(dllexport) void InitializeConfig(CONFIG_HANDLE* handle) {
    g_config = handle;
}

EXTERN_C __declspec(dllexport) bool InitializePlugin(DWORD version) {
    (void)version;
    nzvideomni::LogInfo(L"Nz-Videomni InitializePlugin");
    return true;
}

EXTERN_C __declspec(dllexport) void UninitializePlugin() {
    nzvideomni::LogInfo(L"Nz-Videomni UninitializePlugin");
    g_bridge.Shutdown();
    g_webview_host.Shutdown();
}

EXTERN_C __declspec(dllexport) COMMON_PLUGIN_TABLE* GetCommonPluginTable(void) {
    return &g_common_plugin_table;
}

EXTERN_C __declspec(dllexport) void RegisterPlugin(HOST_APP_TABLE* host) {
    const HINSTANCE hinst = ::GetModuleHandleW(nullptr);

    // Register the window class for our own top-level window.
    WNDCLASSEXW wcex = {};
    wcex.cbSize        = sizeof(WNDCLASSEXW);
    wcex.lpszClassName = NZVIDEOMNI_WINDOW_NAME;
    wcex.lpfnWndProc   = WndProc;
    wcex.hInstance     = hinst;
    wcex.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wcex.hCursor       = ::LoadCursorW(nullptr, IDC_ARROW);
    if (!::RegisterClassExW(&wcex)) {
        nzvideomni::LogError(L"RegisterClassExW failed");
        return;
    }

    // Create the window as WS_POPUP first: the host converts it to a docked
    // WS_CHILD when register_window_client() is called.
    HWND hwnd = ::CreateWindowExW(
        0,
        NZVIDEOMNI_WINDOW_NAME,
        NZVIDEOMNI_WINDOW_NAME,
        WS_POPUP,
        CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT,
        nullptr, nullptr, hinst, nullptr);
    if (hwnd == nullptr) {
        nzvideomni::LogError(L"CreateWindowExW failed");
        return;
    }

    // Fallback status label filling the client area. WebViewHost hides it
    // (SW_HIDE) once the first page load succeeds, and shows it with an error
    // message on an initialization failure or a failed first page load.
    RECT client = {};
    ::GetClientRect(hwnd, &client);
    g_status_label = ::CreateWindowExW(
        0,
        WC_STATICW,
        Translate(L"Loading Nz-Videomni UI...").c_str(),
        WS_VISIBLE | WS_CHILD | SS_LEFT,
        0, 0, client.right, client.bottom,
        hwnd,
        reinterpret_cast<HMENU>(static_cast<INT_PTR>(IDC_STATUS_LABEL)),
        hinst,
        nullptr);

    // Register the window with the host (docks it into the main UI). The
    // display name is translated (Language/*.NzVideomni.aul2); the window class
    // name / creation title above stay the fixed NZVIDEOMNI_WINDOW_NAME identifier.
    const std::wstring display_name = Translate(NZVIDEOMNI_WINDOW_NAME);
    host->register_window_client(display_name.c_str(), hwnd);

    // Acquire the edit handle used to read project data and drive timeline
    // edits, and hand it to the bridge.
    g_edit_handle = host->create_edit_handle();
    g_bridge.SetEditHandle(g_edit_handle);

    // Retain the plugin window for the non-capturing timeline / project
    // callbacks (they PostMessage native-initiated events onto this window).
    g_plugin_hwnd = hwnd;

    // Give the bridge the plugin window so ui.pickFile can parent its modal
    // Open dialog to it.
    g_bridge.SetPluginHwnd(hwnd);

    // Start the bridge's HTTP worker pool and give it a thread-safe way to
    // deliver asynchronous RPC responses: a worker thread posts the response
    // (a heap std::string) to this window, and WndProc forwards it to the page
    // on the UI thread.
    const HWND plugin_hwnd = hwnd;
    g_bridge.Initialize([plugin_hwnd](const std::string& response) {
        auto* payload = new std::string(response);
        if (!::PostMessageW(plugin_hwnd, WM_NZVIDEOMNI_POST_RESPONSE, 0,
                            reinterpret_cast<LPARAM>(payload))) {
            delete payload;
        }
    });

    // Log the page load's outcome (success/failure). Visibility of the
    // fallback label vs. the WebView2 control is handled entirely inside
    // WebViewHost; this callback only logs, per the plan.
    g_webview_host.SetReadyHandler([](bool success) {
        if (success) {
            nzvideomni::LogInfo(L"Nz-Videomni WebView2 panel ready (navigation succeeded)");
        } else {
            nzvideomni::LogError(L"Nz-Videomni WebView2 panel failed to become ready "
                            L"(navigation failed)");
        }
    });

    // Start hosting the Web UI. On failure this reports through g_status_label
    // (localized via the Translate() lambda below, contract v4 Language files).
    g_webview_host.Initialize(
        hwnd, g_status_label,
        [](const std::string& request) -> std::string {
            return g_bridge.HandleMessage(request);
        },
        [](const std::wstring& text) -> std::wstring {
            return Translate(text.c_str());
        });

    // ---- Contract v5: timeline context menus + project-load trigger --------
    // Registered as ADDITIONS to the window-client wiring above; the existing
    // captureFrame / insertMedia / backend paths are untouched. RegisterTimelineMenu
    // null-checks the host entry: if the host does not populate it, it logs and
    // skips, and the feature still works through the WebView2 panel calling
    // timeline.getSelection (the I4 "generate from selection" fallback). Menu
    // names are ASCII keys run through Translate() (Language/*.aul2); the '\' in them
    // builds the submenus (see the menu tables above).
    // REALDEVICE-VERIFY: register_object_menu_param / register_layer_menu_param /
    // register_project_load_handler are populated by AviUtl2 and fire as documented
    // (confirmed on beta52 in 2026-07; register_project_load_handler re-confirmed on the
    // current host on 2026-09-04: VERIFICATION_LOG section 97) (right-click menus on object /
    // empty layer; project load+init), and every alpha item below actually appears/fires
    // under the "Nz-Videomni" submenu.
    RegisterTimelineMenu(host, kObjectMenuItems,
                         sizeof(kObjectMenuItems) / sizeof(kObjectMenuItems[0]),
                         /*is_object=*/true);
    RegisterTimelineMenu(host, kLayerMenuItems,
                         sizeof(kLayerMenuItems) / sizeof(kLayerMenuItems[0]),
                         /*is_object=*/false);
    if (host->register_project_load_handler != nullptr) {
        host->register_project_load_handler(&OnProjectLoad);
        nzvideomni::LogInfo(L"register_project_load_handler: registered");
    } else {
        nzvideomni::LogWarn(L"register_project_load_handler unavailable on this host - orphan "
                       L"provisional scan must be user-triggered");
    }

    nzvideomni::LogInfo(L"Nz-Videomni plugin registered (WebView2 host + edit handle)");
}
