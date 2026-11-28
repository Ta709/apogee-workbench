#include "apogee/ui/mission.hpp"
#include "apogee/astro/astro.hpp"
#include "apogee/solvers/lambert.hpp"
#include "apogee/solvers/porkchop.hpp"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <implot.h>

#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <future>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace apogee::ui;
namespace astro = apogee::astro;
namespace sol = apogee::solvers;

struct ViewCamera { float yaw=0.8f,pitch=0.42f,distance=3.4f; Eigen::Vector3f target=Eigen::Vector3f::Zero(); bool rotatingFrame=false; };
struct RenderState { GLuint vao=0,vbo=0,program=0; GLint uMvp=-1,uColor=-1; bool ok=false; };
struct GpuLine { std::vector<float> v; ImVec4 c; float w=1.0f; GLenum mode=GL_LINES; };
struct AsyncMission { std::atomic<bool> running{false}; std::future<MissionRunResult> future; std::string error; std::optional<MissionRunResult> result; };
struct PorkchopState {
    std::atomic<bool> running{false};
    std::future<sol::PorkchopResult> future;
    sol::PorkchopResult result; bool has=false; std::string error;
    int depN=24, arrN=24; double dep0=0, depSpan=200, arr0=120, arrSpan=320;
    std::vector<float> heat; float minDV=0, maxDV=0;
    int selDep=-1, selArr=-1;
};
struct AppState {
    apogee::ui::Mission mission;
    std::optional<std::filesystem::path> filePath;
    bool dirty=false; std::string status="Ready. No demo simulation loaded."; bool statusError=false;
    int selectedSegment=-1; bool requestOpen=false, requestSaveAs=false, requestNew=false;
    char pathBuf[1024]{}; std::string fileDialogError; bool showAbout=false;
    char commandBuf[256]{};
    AsyncMission run; PorkchopState pork;
    std::vector<double> plotT, plotR, plotV, plotMass;
    ViewCamera camera; RenderState render;
    std::vector<GpuLine> scene;
    std::vector<std::string> console;
};

const char* kVS = R"(#version 450 core
layout(location=0) in vec3 aPos;
uniform mat4 uMvp;
void main(){ gl_Position = uMvp * vec4(aPos,1.0); })";
const char* kFS = R"(#version 450 core
uniform vec4 uColor; out vec4 FragColor; void main(){ FragColor=uColor; })";

GLuint compileShader(GLenum type,const char* src){ GLuint s=glCreateShader(type); glShaderSource(s,1,&src,nullptr); glCompileShader(s); return s; }
void initRender(RenderState& r){ GLuint vs=compileShader(GL_VERTEX_SHADER,kVS), fs=compileShader(GL_FRAGMENT_SHADER,kFS); r.program=glCreateProgram(); glAttachShader(r.program,vs); glAttachShader(r.program,fs); glLinkProgram(r.program); glDeleteShader(vs); glDeleteShader(fs); r.uMvp=glGetUniformLocation(r.program,"uMvp"); r.uColor=glGetUniformLocation(r.program,"uColor"); glGenVertexArrays(1,&r.vao); glGenBuffers(1,&r.vbo); r.ok=true; }

Eigen::Matrix4f perspectiveReverseZ(float fovy,float aspect,float znear){ float f=1.0f/std::tan(fovy*0.5f); Eigen::Matrix4f m=Eigen::Matrix4f::Zero(); m(0,0)=f/aspect; m(1,1)=f; m(2,3)=znear; m(3,2)=-1.0f; return m; }
Eigen::Matrix4f lookAt(const Eigen::Vector3f& eye,const Eigen::Vector3f& c,const Eigen::Vector3f& up){ Eigen::Vector3f f=(c-eye).normalized(), s=f.cross(up).normalized(), u=s.cross(f); Eigen::Matrix4f m=Eigen::Matrix4f::Identity(); m(0,0)=s.x();m(0,1)=s.y();m(0,2)=s.z(); m(1,0)=u.x();m(1,1)=u.y();m(1,2)=u.z(); m(2,0)=-f.x();m(2,1)=-f.y();m(2,2)=-f.z(); m(0,3)=-s.dot(eye); m(1,3)=-u.dot(eye); m(2,3)=f.dot(eye); return m; }
void drawLines(RenderState& r,const GpuLine& ln,const Eigen::Matrix4f& mvp){ if(ln.v.empty())return; glUseProgram(r.program); glUniformMatrix4fv(r.uMvp,1,GL_FALSE,mvp.data()); glUniform4f(r.uColor,ln.c.x,ln.c.y,ln.c.z,ln.c.w); glBindVertexArray(r.vao); glBindBuffer(GL_ARRAY_BUFFER,r.vbo); glBufferData(GL_ARRAY_BUFFER,(GLsizeiptr)(ln.v.size()*sizeof(float)),ln.v.data(),GL_STREAM_DRAW); glEnableVertexAttribArray(0); glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,3*sizeof(float),(void*)0); glLineWidth(ln.w); glDrawArrays(ln.mode,0,(GLsizei)(ln.v.size()/3)); }

void pushLine(GpuLine& g, const Eigen::Vector3f& a, const Eigen::Vector3f& b){ g.v.insert(g.v.end(),{a.x(),a.y(),a.z(),b.x(),b.y(),b.z()}); }
void addSphere(std::vector<GpuLine>& scene, const Eigen::Vector3f& center, float radius, const ImVec4& col, int rings=18, int segs=36){
    GpuLine lon{ {}, col, 1.0f, GL_LINES }; GpuLine lat{ {}, col, 1.0f, GL_LINES };
    for(int i=0;i<segs;++i){ float a0=2.0f*(float)M_PI*i/segs, a1=2.0f*(float)M_PI*(i+1)/segs; for(int r=1;r<rings;++r){ float ph=(float)M_PI*r/rings - (float)M_PI*0.5f; float rr=radius*std::cos(ph), z=radius*std::sin(ph); Eigen::Vector3f p0=center+Eigen::Vector3f(rr*std::cos(a0),rr*std::sin(a0),z), p1=center+Eigen::Vector3f(rr*std::cos(a1),rr*std::sin(a1),z); pushLine(lat,p0,p1);} }
    for(int i=0;i<segs/2;++i){ float lo=2.0f*(float)M_PI*i/(segs/2); for(int r=0;r<rings;++r){ float p0=(float)M_PI*r/rings-(float)M_PI*0.5f, p1=(float)M_PI*(r+1)/rings-(float)M_PI*0.5f; Eigen::Vector3f a=center+Eigen::Vector3f(radius*std::cos(p0)*std::cos(lo),radius*std::cos(p0)*std::sin(lo),radius*std::sin(p0)); Eigen::Vector3f b=center+Eigen::Vector3f(radius*std::cos(p1)*std::cos(lo),radius*std::cos(p1)*std::sin(lo),radius*std::sin(p1)); pushLine(lon,a,b);} }
    scene.push_back(std::move(lat)); scene.push_back(std::move(lon));
}

void buildScene(AppState& app){
    app.scene.clear();
    GpuLine grid{{}, ImVec4(0.15f,0.18f,0.22f,1), 1.0f, GL_LINES};
    for(int i=-12;i<=12;++i){ float t=i*0.25f; pushLine(grid,{ -3,t,0},{3,t,0}); pushLine(grid,{t,-3,0},{t,3,0}); }
    app.scene.push_back(grid);
    if(!app.run.result || app.run.result->samples.empty()) return;
    const auto& samples=app.run.result->samples;
    Eigen::Vector3d origin=Eigen::Vector3d::Zero();
    double scale=1.0; for(const auto& s:samples) scale=std::max(scale,(s.position_m-origin).norm());
    scale=std::max(scale,7.0e6); double inv=1.0/scale;
    auto M=[&](const Eigen::Vector3d& p){ Eigen::Vector3d q=(p-origin)*inv; return Eigen::Vector3f((float)q.x(),(float)q.y(),(float)q.z()); };

    // Central body sphere (Earth default)
    double bodyR=6.3781366e6*inv;
    addSphere(app.scene, Eigen::Vector3f::Zero(), (float)bodyR, ImVec4(0.20f,0.45f,0.95f,1.0f));
    // Axial tilt indicator (23.44 deg)
    GpuLine axis{{}, ImVec4(0.9f,0.9f,0.9f,1.0f), 2.0f, GL_LINES};
    float tilt=23.44f*(float)M_PI/180.0f; Eigen::Vector3f ap(0,-std::sin(tilt)*(float)bodyR*1.3f,std::cos(tilt)*(float)bodyR*1.3f), an=-ap; pushLine(axis,an,ap); app.scene.push_back(axis);

    // Eclipse shadow cone along -Sun
    Eigen::Vector3d sunDir(-1.0,0.15,0.05); sunDir.normalize();
    Eigen::Vector3d u=sunDir.cross(Eigen::Vector3d::UnitZ()); if(u.norm()<1e-6) u=sunDir.cross(Eigen::Vector3d::UnitY()); u.normalize(); Eigen::Vector3d v=sunDir.cross(u).normalized();
    GpuLine shadow{{}, ImVec4(0.25f,0.25f,0.35f,0.6f), 1.0f, GL_LINES};
    for(int i=0;i<64;++i){ double a0=2*M_PI*i/64.0,a1=2*M_PI*(i+1)/64.0; Eigen::Vector3d r0=u*std::cos(a0)+v*std::sin(a0), r1=u*std::cos(a1)+v*std::sin(a1);
        Eigen::Vector3d p0=(-sunDir*6.3781366e6)+r0*6.3781366e6; Eigen::Vector3d p1=(-sunDir*6.3781366e6)+r1*6.3781366e6; Eigen::Vector3d q0=p0-sunDir*scale*2.2;
        pushLine(shadow,M(p0),M(q0)); pushLine(shadow,M(p0),M(p1)); }
    app.scene.push_back(shadow);

    // Trajectory arcs color-coded by segment index heuristic
    GpuLine traj{{}, ImVec4(1.0f,0.72f,0.22f,1.0f), 2.4f, GL_LINE_STRIP};
    for(const auto& s:samples){ auto p=M(s.position_m); traj.v.insert(traj.v.end(),{p.x(),p.y(),p.z()}); }
    app.scene.push_back(traj);

    // Markers: apsides and segment/sample endpoints
    GpuLine markers{{}, ImVec4(0.95f,0.95f,1.0f,1.0f), 1.5f, GL_LINES};
    auto cross=[&](const Eigen::Vector3d& pos,float sz,ImVec4 col){ auto p=M(pos); GpuLine g{{},col,1.8f,GL_LINES}; pushLine(g,p+Eigen::Vector3f(-sz,0,0),p+Eigen::Vector3f(sz,0,0)); pushLine(g,p+Eigen::Vector3f(0,-sz,0),p+Eigen::Vector3f(0,sz,0)); pushLine(g,p+Eigen::Vector3f(0,0,-sz),p+Eigen::Vector3f(0,0,sz)); app.scene.push_back(g); };
    cross(samples.front().position_m,0.03f,ImVec4(0.2f,1.0f,0.4f,1));
    cross(samples.back().position_m,0.03f,ImVec4(1.0f,0.4f,0.2f,1));
    if(samples.size()>3){
        for(size_t i=1;i+1<samples.size();++i){ double r0=samples[i-1].position_m.norm(), r1=samples[i].position_m.norm(), r2=samples[i+1].position_m.norm();
            if((r1>r0 && r1>r2) || (r1<r0 && r1<r2)) cross(samples[i].position_m,0.02f,ImVec4(0.9f,0.4f,1.0f,1)); }
    }
    // delta-v vectors from impulse/finite burn segments in mission
    GpuLine dv{{}, ImVec4(1.0f,0.2f,0.2f,1.0f), 2.0f, GL_LINES};
    for(const auto& seg: app.mission.segments){
        if(const auto* imp=std::get_if<Impulse>(&seg.payload)){
            auto p=M(samples.back().position_m); Eigen::Vector3f d((float)imp->dvxMetersPerSecond,(float)imp->dvyMetersPerSecond,(float)imp->dvzMetersPerSecond); float n=d.norm(); if(n>1e-6f){ d=d/n*0.12f; pushLine(dv,p,p+d); }
        } else if(const auto* fb=std::get_if<FiniteBurn>(&seg.payload)){
            auto p=M(samples.back().position_m); Eigen::Vector3f d((float)fb->directionX,(float)fb->directionY,(float)fb->directionZ); float n=d.norm(); if(n>1e-6f){ d=d/n*0.12f; pushLine(dv,p,p+d); }
        }
    }
    app.scene.push_back(dv);
}

void startRun(AppState& app){
    if(app.run.running.load()) return;
    app.run.error.clear(); app.run.result.reset(); app.run.running.store(true);
    apogee::ui::Mission mc = app.mission;
    app.run.future = std::async(std::launch::async,[mc]() mutable { return executeMission(mc); });
    app.status="Running mission asynchronously..."; app.statusError=false; app.console.push_back(app.status);
}
void pollRun(AppState& app){
    if(!app.run.running.load()) return;
    if(app.run.future.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) return;
    try{
        app.run.result = app.run.future.get();
        app.status="Run complete: "+std::to_string(app.run.result->samples.size())+" samples, "+std::to_string(app.run.result->statistics.accepted_steps)+" accepted steps."; app.statusError=false;
        app.console.push_back(app.status);
        app.plotT.clear(); app.plotR.clear(); app.plotV.clear(); app.plotMass.clear();
        const double t0 = app.run.result->samples.front().epoch.tdb_seconds;
        for(const auto& s: app.run.result->samples){ app.plotT.push_back(s.epoch.tdb_seconds-t0); app.plotR.push_back(s.position_m.norm()/1000.0); app.plotV.push_back(s.velocity_mps.norm()/1000.0); app.plotMass.push_back(s.mass_kg); }
        buildScene(app);
    } catch(const std::exception& e){ app.run.error=e.what(); app.status=std::string("Run failed: ")+e.what(); app.statusError=true; app.console.push_back(app.status); }
    app.run.running.store(false);
}

void addSegment(AppState& app, SegmentPayload payload){ app.mission.segments.push_back(makeSegment(std::move(payload), app.mission.segments.size()+1)); app.selectedSegment=(int)app.mission.segments.size()-1; app.dirty=true; }

void applyPorkchopSelection(AppState& app){
    if(!app.pork.has || app.pork.selDep<0 || app.pork.selArr<0) return;
    size_t idx=(size_t)app.pork.selDep*app.pork.result.arrival_count + (size_t)app.pork.selArr;
    if(idx>=app.pork.result.cells.size()) return;
    const auto& cell=app.pork.result.cells[idx];
    if(!cell.success) { app.status="Selected porkchop cell has no valid Lambert solution."; app.statusError=true; return; }
    // Update or create transfer segment using Lambert solution
    int transferIdx=-1;
    for(int i=0;i<(int)app.mission.segments.size();++i){ if(std::holds_alternative<Impulse>(app.mission.segments[i].payload)) { transferIdx=i; break; } }
    if(transferIdx<0){ addSegment(app, Impulse{}); transferIdx=(int)app.mission.segments.size()-1; }
    auto& seg=app.mission.segments[transferIdx];
    auto& imp=std::get<Impulse>(seg.payload);
    // Use departure delta-v components in km/s converted to m/s as transfer seed
    imp.dvxMetersPerSecond = cell.transfer.departure_velocity_mps.x();
    imp.dvyMetersPerSecond = cell.transfer.departure_velocity_mps.y();
    imp.dvzMetersPerSecond = cell.transfer.departure_velocity_mps.z();
    imp.frame = "J2000";
    app.status="Porkchop selection applied to transfer impulse (dep="+std::to_string(app.pork.selDep)+", arr="+std::to_string(app.pork.selArr)+", dv="+std::to_string(cell.total_delta_v_mps)+" m/s)."; app.statusError=false; app.dirty=true; app.console.push_back(app.status);
}

void startPorkchop(AppState& app){
    if(app.pork.running.load()) return;
    app.pork.running.store(true); app.pork.has=false; app.pork.error.clear(); app.pork.selDep=app.pork.selArr=-1;
    int nd=std::max(2,app.pork.depN), na=std::max(2,app.pork.arrN);
    double dep0=app.pork.dep0, depSpan=app.pork.depSpan, arr0=app.pork.arr0, arrSpan=app.pork.arrSpan;
    app.pork.future = std::async(std::launch::async,[nd,na,dep0,depSpan,arr0,arrSpan](){
        sol::PorkchopRequest req;
        req.central_body_mu_m3_s2 = astro::BodyCatalog::get("Sun").gm_m3ps2.value();
        astro::LowPrecisionAnalyticEphemeris eph;
        req.departure_body = {"Earth", [eph](const astro::Epoch& e)->sol::BodyStateEvaluation{ try{ auto s=eph.state("Earth","Sun",e).state; return {s,{}}; } catch(const std::exception& ex){ return {std::nullopt, ex.what()}; } }};
        req.arrival_body   = {"Mars",  [eph](const astro::Epoch& e)->sol::BodyStateEvaluation{ try{ auto s=eph.state("Mars","Sun",e).state;  return {s,{}}; } catch(const std::exception& ex){ return {std::nullopt, ex.what()}; } }};
        for(int i=0;i<nd;++i) req.departure_epochs.push_back(astro::Epoch{(dep0 + depSpan*i/(nd-1))*86400.0});
        for(int j=0;j<na;++j) req.arrival_epochs.push_back(astro::Epoch{(arr0 + arrSpan*j/(na-1))*86400.0});
        return sol::evaluate_porkchop(req);
    });
    app.status="Computing porkchop asynchronously..."; app.statusError=false; app.console.push_back(app.status);
}
void pollPorkchop(AppState& app){
    if(!app.pork.running.load()) return;
    if(app.pork.future.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) return;
    try{
        app.pork.result = app.pork.future.get(); app.pork.has=true;
        app.pork.heat.assign(app.pork.result.cells.size(), NAN);
        float mn=1e30f,mx=-1e30f;
        for(size_t i=0;i<app.pork.result.cells.size();++i){ const auto& c=app.pork.result.cells[i]; if(c.success){ float v=(float)c.total_delta_v_mps; app.pork.heat[i]=v; mn=std::min(mn,v); mx=std::max(mx,v);} }
        if(mn>mx){ mn=0; mx=1; }
        app.pork.minDV=mn; app.pork.maxDV=mx;
        app.status="Porkchop complete: "+std::to_string(app.pork.result.completed_cells)+" cells."; app.console.push_back(app.status);
    } catch(const std::exception& e){ app.pork.error=e.what(); app.status="Porkchop failed: "+app.pork.error; app.statusError=true; app.console.push_back(app.status); }
    app.pork.running.store(false);
}

void handleShortcuts(AppState& app, GLFWwindow* window){
    ImGuiIO& io=ImGui::GetIO();
    if(io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_Q)) glfwSetWindowShouldClose(window, GLFW_TRUE);
    if(io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_S)){ if(app.filePath){ try{ saveMissionJson(app.mission,*app.filePath); app.dirty=false; app.status="Saved."; app.console.push_back(app.status);}catch(const std::exception& e){app.status=e.what(); app.statusError=true;} } else app.requestSaveAs=true; }
    if(io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_O)) app.requestOpen=true;
    if(io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_N)) app.requestNew=true;
    if(ImGui::IsKeyPressed(ImGuiKey_F5)) startRun(app);
}



void helpMarker(const char* desc){
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::TextDisabled("(?)");
    if (ImGui::BeginItemTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 40.0f);
        ImGui::TextUnformatted(desc);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}
void tip(const char* desc){ if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", desc); }
void fieldNote(const char* text){ ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.65f,0.70f,0.78f,1.0f)); ImGui::TextWrapped("%s", text); ImGui::PopStyleColor(); }

std::vector<std::filesystem::path> discoverSampleMissions(){
    std::vector<std::filesystem::path> out;
    namespace fs = std::filesystem;
    std::vector<fs::path> roots = {fs::current_path()/"samples", fs::current_path().parent_path()/"samples"};
    try { roots.push_back(fs::path(fs::current_path())/".."/"samples"); } catch(...) {}
    for (const auto& root : roots) {
        std::error_code ec;
        if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
        for (const auto& e : fs::directory_iterator(root, ec)) {
            if (ec) break;
            if (e.is_regular_file(ec) && e.path().extension() == ".json") out.push_back(e.path());
        }
        if (!out.empty()) break;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}
void handleDialogs(AppState& app){
    if(app.requestNew){ ImGui::OpenPopup("New Mission"); app.requestNew=false; }
    if(app.requestOpen){ ImGui::OpenPopup("Open Mission"); app.requestOpen=false; std::snprintf(app.pathBuf,sizeof(app.pathBuf),"C:\\\\Users\\\\comp\\\\CODE\\\\Apogee Workbench\\\\mission.json"); }
    if(app.requestSaveAs){ ImGui::OpenPopup("Save Mission As"); app.requestSaveAs=false; std::snprintf(app.pathBuf,sizeof(app.pathBuf),"C:\\\\Users\\\\comp\\\\CODE\\\\Apogee Workbench\\\\mission.json"); }
    if(ImGui::BeginPopupModal("New Mission",nullptr,ImGuiWindowFlags_AlwaysAutoResize)){ ImGui::Text("Discard current mission?"); if(ImGui::Button("Yes")){ app.mission=apogee::ui::Mission{}; app.filePath.reset(); app.dirty=false; app.run.result.reset(); app.selectedSegment=-1; app.console.push_back("New mission."); ImGui::CloseCurrentPopup(); } ImGui::SameLine(); if(ImGui::Button("No")) ImGui::CloseCurrentPopup(); ImGui::EndPopup(); }
    if(ImGui::BeginPopupModal("Open Mission",nullptr,ImGuiWindowFlags_AlwaysAutoResize)){ ImGui::InputText("Path",app.pathBuf,sizeof(app.pathBuf)); if(!app.fileDialogError.empty()) ImGui::TextColored(ImVec4(1,0.4f,0.4f,1),"%s",app.fileDialogError.c_str()); if(ImGui::Button("Open")){ try{ app.mission=loadMissionJson(app.pathBuf); app.filePath=app.pathBuf; app.dirty=false; app.run.result.reset(); app.selectedSegment=-1; app.fileDialogError.clear(); app.status="Opened mission."; app.console.push_back(app.status); ImGui::CloseCurrentPopup(); }catch(const std::exception& e){ app.fileDialogError=e.what(); } } ImGui::SameLine(); if(ImGui::Button("Cancel")){ app.fileDialogError.clear(); ImGui::CloseCurrentPopup(); } ImGui::EndPopup(); }
    if(ImGui::BeginPopupModal("Save Mission As",nullptr,ImGuiWindowFlags_AlwaysAutoResize)){ ImGui::InputText("Path",app.pathBuf,sizeof(app.pathBuf)); if(!app.fileDialogError.empty()) ImGui::TextColored(ImVec4(1,0.4f,0.4f,1),"%s",app.fileDialogError.c_str()); if(ImGui::Button("Save")){ try{ saveMissionJson(app.mission,app.pathBuf); app.filePath=app.pathBuf; app.dirty=false; app.status="Saved."; app.fileDialogError.clear(); app.console.push_back(app.status); ImGui::CloseCurrentPopup(); }catch(const std::exception& e){ app.fileDialogError=e.what(); } } ImGui::SameLine(); if(ImGui::Button("Cancel")){ app.fileDialogError.clear(); ImGui::CloseCurrentPopup(); } ImGui::EndPopup(); }
    if(app.showAbout) ImGui::OpenPopup("About");
    if(ImGui::BeginPopupModal("About",&app.showAbout,ImGuiWindowFlags_AlwaysAutoResize)){ ImGui::Text("Apogee Workbench"); ImGui::Separator(); ImGui::TextWrapped("An independent open-source C++20 trajectory design and 3D orbital mechanics workbench inspired by NASA's Copernicus architecture. Not affiliated with or endorsed by NASA."); ImGui::Spacing(); ImGui::TextDisabled("Strict SI internal units, JSON mission persistence, async execution."); if(ImGui::Button("Close")) ImGui::CloseCurrentPopup(); ImGui::EndPopup(); }
}

float drawMainMenuBar(AppState& app, GLFWwindow* window){
    float menuH = 0.0f;
    if (ImGui::BeginMainMenuBar()) {
        menuH = ImGui::GetFrameHeight();
        if (ImGui::BeginMenu("File")) {
            if (ImGui::MenuItem("New","Ctrl+N")) app.requestNew=true;
            if (ImGui::MenuItem("Open...","Ctrl+O")) app.requestOpen=true;
            if (ImGui::BeginMenu("Open Sample...")) {
                auto samples = discoverSampleMissions();
                if (samples.empty()) { ImGui::TextDisabled("No samples found in ./samples"); }
                for (const auto& sp : samples) {
                    std::string label = sp.filename().string();
                    if (ImGui::MenuItem(label.c_str())) {
                        try {
                            app.mission = loadMissionJson(sp);
                            app.filePath.reset();
                            app.dirty=false; app.run.result.reset(); app.selectedSegment=-1; app.run.error.clear();
                            app.plotT.clear(); app.plotR.clear(); app.plotV.clear(); app.plotMass.clear(); app.scene.clear();
                            app.status = "Loaded sample: " + label; app.statusError=false; app.console.push_back(app.status);
                        } catch (const std::exception& e) { app.status = std::string("Sample load failed: ") + e.what(); app.statusError=true; app.console.push_back(app.status); }
                    }
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("Load sample mission: %s\nStartup remains blank by default; samples are loaded only on user action.", sp.filename().string().c_str());
                }
                ImGui::EndMenu();
            }
            if (ImGui::MenuItem("Save","Ctrl+S")) { if (app.filePath) { try { saveMissionJson(app.mission,*app.filePath); app.dirty=false; app.status="Saved."; } catch (const std::exception& e) { app.status=e.what(); app.statusError=true; } } else app.requestSaveAs=true; }
            if (ImGui::MenuItem("Save As...")) app.requestSaveAs=true;
            ImGui::Separator();
            if (ImGui::MenuItem("Exit","Ctrl+Q")) glfwSetWindowShouldClose(window,GLFW_TRUE);
            ImGui::EndMenu();
        }
        if (ImGui::BeginMenu("Run")) { if (ImGui::MenuItem("Execute","F5")) startRun(app); if (ImGui::MenuItem("Porkchop")) startPorkchop(app); ImGui::EndMenu(); }
        if (ImGui::BeginMenu("View")) { ImGui::MenuItem("Rotating frame",nullptr,&app.camera.rotatingFrame); ImGui::EndMenu(); }
        if (ImGui::BeginMenu("Help")) { if (ImGui::MenuItem("About")) app.showAbout=true; ImGui::EndMenu(); }
        ImGui::EndMainMenuBar();
    }
    if (menuH <= 0.0f) menuH = ImGui::GetFrameHeight();
    return menuH;
}

void drawTopToolbar(AppState& app, float menuH, float toolbarH){
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, vp->Pos.y + menuH));
    ImGui::SetNextWindowSize(ImVec2(vp->Size.x, toolbarH));
    ImGuiWindowFlags f = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8, 6));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    if (ImGui::Begin("##TopToolbar", nullptr, f)) {
        if (ImGui::Button("Execute (F5)")) startRun(app);
        tip("Execute (F5): Runs the full mission asynchronously. The UI stays responsive while propagation, solvers, and targeters execute.");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(240);
        ImGui::InputTextWithHint("##cmd","Command search (future use)...", app.commandBuf, sizeof(app.commandBuf));
        tip("Command Search: Reserved command palette field. Currently stores text only; use File/Run menus for actions.");
        ImGui::SameLine();
        ImGui::TextDisabled("Time Zoom [x]");
        tip("Time Zoom [x]: Visual timeline scaling for plot/time inspection. Does not change physics; 1.00x is normal.");
        ImGui::SameLine();
        static float timeZoom=1.0f; ImGui::SetNextItemWidth(150); ImGui::SliderFloat("##tz",&timeZoom,0.1f,10.0f,"%.2fx");
        tip("Time Zoom [x]: 0.1x compresses time, 10x expands. Typical use 0.5x-2x for inspection.");
        ImGui::SameLine();
        ImGui::TextDisabled("| Frame: %s", app.camera.rotatingFrame?"CR3BP rotating":"Inertial/J2000");
        tip("Display Frame: Inertial/J2000 shows non-rotating inertial view. CR3BP rotating locks display to synodic rotating frame for Earth-Moon CR3BP visualization.");
    }
    ImGui::End();
    ImGui::PopStyleVar(3);
}

void drawIterations(AppState& app){
    ImGui::Begin("Iterations Control / Function Values");
    ImGui::BeginChild("iter_scroll", ImVec2(0,0), false, ImGuiWindowFlags_AlwaysVerticalScrollbar);
    ImGui::TextDisabled("ITERATIONS CONTROL"); ImGui::Separator();
    fieldNote("Run the active mission or compute a porkchop grid. Nothing runs until you click Execute/Run.");
    if(app.run.running.load()) ImGui::TextColored(ImVec4(1,0.8f,0.2f,1),"Running mission...");
    else if(ImGui::Button("Run Mission [F5]", ImVec2(-1,0))) startRun(app);
    tip("Run Mission [F5]: Executes all mission segments in order using the selected integrator and dynamics. Typical run: milliseconds to seconds depending on duration and tolerances.");
    if(ImGui::Button("Compute Porkchop Grid", ImVec2(-1,0))) startPorkchop(app);
    tip("Compute Porkchop Grid: Builds a departure/arrival Lambert delta-v grid for the configured bodies and date windows. Useful for transfer planning; lower C3/Δv regions are usually easier.");
    if(ImGui::Button("Clear Run Result", ImVec2(-1,0))){ app.run.result.reset(); app.run.error.clear(); app.plotT.clear(); app.plotR.clear(); app.plotV.clear(); app.plotMass.clear(); app.scene.clear(); app.status="Run result cleared."; app.statusError=false; }
    tip("Clear Run Result: Removes current samples/plots/events from the UI. It does not delete mission segments or JSON files.");

    ImGui::Separator(); ImGui::TextDisabled("FUNCTION VALUES");
    if(app.run.result){
        if(ImGui::BeginTable("fv",2,ImGuiTableFlags_RowBg|ImGuiTableFlags_BordersInnerV|ImGuiTableFlags_SizingStretchProp)){
            ImGui::TableSetupColumn("Metric", ImGuiTableColumnFlags_WidthStretch, 0.62f);
            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch, 0.38f);
            ImGui::TableHeadersRow();
            auto row=[&](const char* k, const std::string& v, const char* t){ ImGui::TableNextRow(); ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(k); tip(t); ImGui::TableSetColumnIndex(1); ImGui::TextWrapped("%s", v.c_str()); };
            row("Samples [count]", std::to_string(app.run.result->samples.size()), "Samples [count]: Number of stored trajectory states. More samples give smoother plots but use more memory.");
            row("Accepted Steps [count]", std::to_string(app.run.result->statistics.accepted_steps), "Accepted Steps [count]: Integrator steps that met error tolerances. Higher means more work or tighter tolerances.");
            row("Rejected Steps [count]", std::to_string(app.run.result->statistics.rejected_steps), "Rejected Steps [count]: Steps retried because error was too large. Some are normal; many indicate stiff dynamics or tight tolerances.");
            row("Derivative Evals [count]", std::to_string(app.run.result->statistics.derivative_evaluations), "Derivative Evaluations [count]: Number of dynamics/right-hand-side calls. Main cost driver for propagation.");
            row("Events [count]", std::to_string(app.run.result->events.size()), "Events [count]: Recorded mission/propagation events (segment ends, CR3BP markers, etc.).");
            row("Targeter Iters [count]", std::to_string(app.run.result->targeterHistory.size()), "Targeter Iterations [count]: Total recorded targeter trial points. Use Convergence tab to inspect residual reduction.");
            ImGui::EndTable();
        }
        if(!app.run.result->targeterDiagnostics.empty()){
            ImGui::Spacing(); ImGui::TextDisabled("Targeter Diagnostics"); tip("Targeter Diagnostics: Per-targeter status such as converged, skipped, or max_iterations.");
            ImGui::TextWrapped("%s", app.run.result->targeterDiagnostics.c_str());
        }
    } else {
        ImGui::TextWrapped("No run data. Execute mission to populate values.");
        fieldNote("Tip: Add an Initial State and a Propagate segment, then press Execute.");
    }
    ImGui::EndChild();
    ImGui::End();
}

void drawSegments(AppState& app){
    ImGui::Begin("Segments / Plots");
    ImGui::BeginChild("seg_scroll", ImVec2(0,0), false, ImGuiWindowFlags_AlwaysVerticalScrollbar);
    ImGui::TextDisabled("SEGMENTS"); ImGui::Separator();
    fieldNote("Build a mission in order: Initial State, then Propagate/Maneuver/Targeter segments.");
    if(ImGui::SmallButton("+Initial")) addSegment(app, InitialState{});
    tip("+Initial: Creates an initial spacecraft state (epoch, frame, position, velocity, mass). Exactly one Initial State is typically the first segment.");
    ImGui::SameLine();
    if(ImGui::SmallButton("+Prop")) addSegment(app, Propagate{});
    tip("+Prop: Adds a propagation segment that advances time using selected dynamics/integrator. Duration can be positive or negative depending on model use.");
    ImGui::SameLine();
    if(ImGui::SmallButton("+Imp")) addSegment(app, Impulse{});
    tip("+Imp: Instantaneous delta-v maneuver. Changes velocity immediately and uses Isp for ideal-rocket mass change.");
    ImGui::SameLine();
    if(ImGui::SmallButton("+Burn")) addSegment(app, FiniteBurn{});
    tip("+Burn: Continuous thrust over time. Uses thrust [N], Isp [s], duration [s], and direction; mass depletes during burn.");
    ImGui::SameLine();
    if(ImGui::SmallButton("+Tgt")) addSegment(app, Targeter{});
    tip("+Tgt: Differential-correction targeter. Adjusts a selected variable to drive an objective residual toward target within tolerance.");

    float listH = std::max(140.0f, ImGui::GetContentRegionAvail().y * 0.38f);
    ImGui::BeginChild("seglist", ImVec2(0,listH), true, ImGuiWindowFlags_AlwaysVerticalScrollbar);
    for(int i=0;i<(int)app.mission.segments.size();++i){
        auto& seg=app.mission.segments[i];
        bool sel = app.selectedSegment==i;
        bool hasRun = app.run.result && !app.run.result->samples.empty();
        ImVec4 dot = sel?ImVec4(0.30f,0.80f,1.0f,1.0f):(hasRun?ImVec4(0.35f,0.95f,0.45f,1.0f):ImVec4(0.85f,0.75f,0.25f,1.0f));
        ImGui::TextColored(dot, "*"); ImGui::SameLine();
        std::string label = std::to_string(i+1)+". "+segmentType(seg.payload)+" - "+seg.name;
        if(ImGui::Selectable(label.c_str(), sel, ImGuiSelectableFlags_None, ImVec2(0,0))) app.selectedSegment=i;
        if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("Segment %d (%s): Click to edit parameters in Mission Config / Inspector.", i+1, segmentType(seg.payload).c_str());
    }
    ImGui::EndChild();

    ImGui::Separator(); ImGui::TextDisabled("PLOTS");
    if(!app.plotT.empty() && ImPlot::BeginPlot("Quick Telemetry (SI display: km, km/s)", ImVec2(-1, std::max(160.0f, ImGui::GetContentRegionAvail().y - 8.0f)))){
        ImPlot::SetupAxes("Time since first sample [s]", "Radius [km] / Speed [km/s]");
        ImPlot::PlotLine("Radius [km]", app.plotT.data(), app.plotR.data(), (int)app.plotT.size());
        ImPlot::PlotLine("Speed [km/s]", app.plotT.data(), app.plotV.data(), (int)app.plotT.size());
        if(ImPlot::IsPlotHovered()) ImGui::SetTooltip("Quick Telemetry: Radius is distance from central body origin; speed is inertial velocity magnitude. Use for sanity checks after propagation.");
        ImPlot::EndPlot();
    } else {
        ImGui::TextWrapped("No telemetry. Run a mission to populate quick plots.");
    }
    ImGui::EndChild();
    ImGui::End();
}

void drawViewport(AppState& app){
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0,0,0,1));
    ImGui::Begin("3D Graphics");
    ImGui::PopStyleColor();
    ImGui::TextDisabled("Frame: %s", app.camera.rotatingFrame?"CR3BP rotating":"Inertial"); ImGui::SameLine();
    ImGui::Checkbox("Rotating Display Frame", &app.camera.rotatingFrame);
    tip("Rotating Display Frame: Toggles visual frame lock. Inertial/J2000 keeps axes fixed; CR3BP rotating spins display for synodic intuition. Physics data remains mission-frame.");
    ImGui::SameLine(); ImGui::TextDisabled("| LMB orbit, wheel zoom");
    ImVec2 size = ImGui::GetContentRegionAvail();
    if(size.x < 64) size.x=64;
    if(size.y < 64) size.y=64;
    static GLuint fbo=0,colorTex=0,depthTex=0; static int fbw=0,fbh=0;
    if(fbw!=(int)size.x || fbh!=(int)size.y){
        fbw=(int)size.x; fbh=(int)size.y;
        if(!fbo) glGenFramebuffers(1,&fbo);
        if(!colorTex) glGenTextures(1,&colorTex);
        if(!depthTex) glGenTextures(1,&depthTex);
        glBindTexture(GL_TEXTURE_2D,colorTex); glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,fbw,fbh,0,GL_RGBA,GL_UNSIGNED_BYTE,nullptr); glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR); glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
        glBindTexture(GL_TEXTURE_2D,depthTex); glTexImage2D(GL_TEXTURE_2D,0,GL_DEPTH_COMPONENT32F,fbw,fbh,0,GL_DEPTH_COMPONENT,GL_FLOAT,nullptr);
        glBindFramebuffer(GL_FRAMEBUFFER,fbo); glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,colorTex,0); glFramebufferTexture2D(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_TEXTURE_2D,depthTex,0); glBindFramebuffer(GL_FRAMEBUFFER,0);
    }
    ImGui::InvisibleButton("vpdrag", size, ImGuiButtonFlags_MouseButtonLeft|ImGuiButtonFlags_MouseButtonRight);
    if(ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left)){ auto d=ImGui::GetIO().MouseDelta; app.camera.yaw += d.x*0.01f; app.camera.pitch = std::clamp(app.camera.pitch + d.y*0.01f, -1.5f,1.5f); }
    if(ImGui::IsItemHovered()) app.camera.distance = std::clamp(app.camera.distance - ImGui::GetIO().MouseWheel*0.25f, 0.5f, 80.0f);

    glBindFramebuffer(GL_FRAMEBUFFER,fbo); glViewport(0,0,fbw,fbh);
    glEnable(GL_DEPTH_TEST); glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE); glClearDepthf(0.0f); glDepthFunc(GL_GEQUAL);
    glClearColor(0,0,0,1); glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
    float aspect=(float)fbw/(float)std::max(1,fbh);
    Eigen::Matrix4f proj = perspectiveReverseZ(45.0f*(float)M_PI/180.0f, aspect, 0.01f);
    float cy=std::cos(app.camera.yaw), sy=std::sin(app.camera.yaw), cp=std::cos(app.camera.pitch), sp=std::sin(app.camera.pitch);
    Eigen::Vector3f eye = app.camera.target + Eigen::Vector3f(cy*cp,sy*cp,sp)*app.camera.distance;
    Eigen::Matrix4f view = lookAt(eye, app.camera.target, Eigen::Vector3f(0,0,1));
    Eigen::Matrix4f model = Eigen::Matrix4f::Identity();
    if(app.camera.rotatingFrame){ // simple CR3BP-style display rotation about Z for visual lock
        static float rot=0.0f; rot += 0.002f; float c=std::cos(rot), s=std::sin(rot); model(0,0)=c; model(0,1)=-s; model(1,0)=s; model(1,1)=c; }
    Eigen::Matrix4f mvp = proj*view*model;
    for(const auto& ln: app.scene) drawLines(app.render, ln, mvp);
    glBindFramebuffer(GL_FRAMEBUFFER,0);
    ImGui::SetCursorScreenPos(ImGui::GetItemRectMin());
    ImGui::Image((ImTextureID)(intptr_t)colorTex, size, ImVec2(0,1), ImVec2(1,0));
    // HUD overlay kept clear of edges/bars
    ImVec2 pmin = ImGui::GetItemRectMin();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddText(ImVec2(pmin.x+12, pmin.y+10), IM_COL32(200,210,220,220), "3D View: orbit/pan/zoom | XYZ markers offset for readability");
    dl->AddText(ImVec2(pmin.x+12, pmin.y+28), IM_COL32(255,120,120,220), "X"); dl->AddText(ImVec2(pmin.x+28, pmin.y+28), IM_COL32(120,255,120,220), "Y"); dl->AddText(ImVec2(pmin.x+44, pmin.y+28), IM_COL32(120,170,255,220), "Z");
    ImGui::End();
}

void drawBottomPanels(AppState& app){
    ImGui::Begin("Console / Porkchop / Convergence");
    if(ImGui::BeginTabBar("bottom")){
        if(ImGui::BeginTabItem("Console")){
            ImGui::BeginChild("consolelog", ImVec2(0,0), true, ImGuiWindowFlags_AlwaysVerticalScrollbar);
            if(app.console.empty()) ImGui::TextDisabled("Console is empty. Run a mission or load a sample.");
            for(const auto& l: app.console) ImGui::TextWrapped("%s", l.c_str());
            if(ImGui::GetScrollY() >= ImGui::GetScrollMaxY()) ImGui::SetScrollHereY(1.0f);
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        if(ImGui::BeginTabItem("Porkchop")){
            ImGui::BeginChild("pork_scroll", ImVec2(0,0), false, ImGuiWindowFlags_AlwaysVerticalScrollbar);
            fieldNote("Porkchop: scans departure/arrival windows and estimates Lambert transfer Δv. Click a valid cell to apply departure Δv to an Impulse segment.");
            ImGui::SetNextItemWidth(110); ImGui::InputInt("Departure Samples [count]",&app.pork.depN);
            tip("Departure Samples [count]: Number of departure grid points. Typical 12-48. More points = finer plot but slower compute.");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(110); ImGui::InputInt("Arrival Samples [count]",&app.pork.arrN);
            tip("Arrival Samples [count]: Number of arrival grid points. Typical 12-48.");
            ImGui::SetNextItemWidth(140); ImGui::InputDouble("Departure Start [days]",&app.pork.dep0,0,0,"%.1f");
            tip("Departure Start [days]: Start of departure window in mission-relative days (UI convention for this grid). Example: 0 for now.");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(140); ImGui::InputDouble("Departure Span [days]",&app.pork.depSpan,0,0,"%.1f");
            tip("Departure Span [days]: Width of departure search window. Typical Earth-Mars 200-400 days.");
            ImGui::SetNextItemWidth(140); ImGui::InputDouble("Arrival Start [days]",&app.pork.arr0,0,0,"%.1f");
            tip("Arrival Start [days]: Start of arrival window in days. Must be after departure for a physical transfer.");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(140); ImGui::InputDouble("Arrival Span [days]",&app.pork.arrSpan,0,0,"%.1f");
            tip("Arrival Span [days]: Width of arrival search window. Typical Earth-Mars 200-500 days.");
            if(!app.pork.running.load() && ImGui::Button("Compute Porkchop")) startPorkchop(app);
            tip("Compute Porkchop: Runs asynchronous Lambert grid evaluation. UI remains responsive; result appears when complete.");
            if(app.pork.running.load()) { ImGui::SameLine(); ImGui::TextColored(ImVec4(1,0.8f,0.2f,1),"Computing..."); }
            if(app.pork.has && !app.pork.heat.empty()){
                static ImPlotColormap map = ImPlotColormap_Viridis;
                ImPlot::PushColormap(map);
                ImVec2 plotSize(-ImGui::GetStyle().ScrollbarSize - 80.0f, std::max(220.0f, ImGui::GetContentRegionAvail().y - 30.0f));
                if(ImPlot::BeginPlot("Delta-V Porkchop [m/s]", plotSize)){
                    ImPlot::SetupAxes("Arrival sample [index]","Departure sample [index]");
                    ImPlot::PlotHeatmap("Δv [m/s]", app.pork.heat.data(), (int)app.pork.result.departure_count, (int)app.pork.result.arrival_count, app.pork.minDV, app.pork.maxDV, nullptr, ImPlotPoint(0,0), ImPlotPoint((double)app.pork.result.arrival_count,(double)app.pork.result.departure_count));
                    if(ImPlot::IsPlotHovered() && ImGui::IsMouseClicked(0)){
                        ImPlotPoint p = ImPlot::GetPlotMousePos();
                        int a = std::clamp((int)p.x, 0, (int)app.pork.result.arrival_count-1);
                        int d = std::clamp((int)p.y, 0, (int)app.pork.result.departure_count-1);
                        app.pork.selDep=d; app.pork.selArr=a; applyPorkchopSelection(app);
                    }
                    if(ImPlot::IsPlotHovered()) ImGui::SetTooltip("Porkchop Heatmap: Color = total transfer Δv [m/s]. Lower is usually cheaper. Click a cell to apply its Lambert departure Δv to an Impulse segment.");
                    ImPlot::EndPlot();
                }
                ImGui::SameLine();
                ImPlot::ColormapScale("dV [m/s]", app.pork.minDV, app.pork.maxDV, ImVec2(70, plotSize.y));
                ImPlot::PopColormap();
                if(app.pork.selDep>=0) ImGui::TextWrapped("Selected cell: departure=%d, arrival=%d. Applied to transfer impulse if valid.", app.pork.selDep, app.pork.selArr);
            } else {
                ImGui::TextWrapped("No porkchop computed. Set departure/arrival windows and click Compute Porkchop.");
            }
            if(!app.pork.error.empty()) ImGui::TextColored(ImVec4(1,0.4f,0.4f,1),"%s", app.pork.error.c_str());
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        if(ImGui::BeginTabItem("Convergence")){
            ImGui::BeginChild("conv_scroll", ImVec2(0,0), false, ImGuiWindowFlags_AlwaysVerticalScrollbar);
            fieldNote("Convergence: shows targeter residual magnitude per iteration. Lower residual means closer to the target.");
            if(app.run.result && !app.run.result->targeterHistory.empty()){
                std::vector<double> xs, ys;
                for(const auto& h: app.run.result->targeterHistory){ xs.push_back((double)h.iteration); ys.push_back(std::max(1e-16, std::abs(h.residual))); }
                if(ImPlot::BeginPlot("Targeter Residual Norm |f(x)|", ImVec2(-1,-1))){
                    ImPlot::SetupAxes("Iteration [count]","|Residual| [objective units]");
                    ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
                    ImPlot::PlotLine("Residual", xs.data(), ys.data(), (int)xs.size());
                    ImPlot::PlotScatter("Residual Points", xs.data(), ys.data(), (int)xs.size());
                    if(ImPlot::IsPlotHovered()) ImGui::SetTooltip("Targeter Convergence: log-scale residual norm. A downward trend indicates convergence; flat/noisy may need better initial guess, perturbation, or tolerance.");
                    ImPlot::EndPlot();
                }
            } else {
                ImGui::TextWrapped("No targeter convergence history. Run a mission with a Targeter segment.");
            }
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::End();
}

bool inputD(const char* label,double& v,const char* fmt="%.6g"){ ImGui::SetNextItemWidth(-FLT_MIN); return ImGui::InputDouble(label,&v,0,0,fmt); }

static bool inputDoubleField(const char* label, double& v, const char* unit, const char* tooltip, const char* fmt="%.6g"){
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextWrapped("%s", label);
    if(unit && *unit){ ImGui::SameLine(0,4); ImGui::TextDisabled("[%s]", unit); }
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", tooltip);
    ImGui::TableSetColumnIndex(1);
    ImGui::SetNextItemWidth(-FLT_MIN);
    std::string id = std::string("##") + label;
    bool changed = ImGui::InputDouble(id.c_str(), &v, 0, 0, fmt);
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", tooltip);
    return changed;
}
static bool inputIntField(const char* label, int& v, const char* unit, const char* tooltip){
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextWrapped("%s", label);
    if(unit && *unit){ ImGui::SameLine(0,4); ImGui::TextDisabled("[%s]", unit); }
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", tooltip);
    ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-FLT_MIN);
    std::string id = std::string("##") + label;
    bool changed = ImGui::InputInt(id.c_str(), &v);
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", tooltip);
    return changed;
}
static bool inputTextField(const char* label, std::string& v, const char* tooltip){
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextWrapped("%s", label);
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", tooltip);
    ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-FLT_MIN);
    char buf[512]; std::snprintf(buf,sizeof(buf), "%s", v.c_str());
    std::string id = std::string("##") + label;
    bool changed = ImGui::InputText(id.c_str(), buf, sizeof(buf));
    if(changed) v = buf;
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", tooltip);
    return changed;
}
static bool checkboxField(const char* label, bool& v, const char* tooltip){
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextWrapped("%s", label);
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", tooltip);
    ImGui::TableSetColumnIndex(1);
    std::string id = std::string("##") + label;
    bool changed = ImGui::Checkbox(id.c_str(), &v);
    if(ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", tooltip);
    return changed;
}

void drawInspector(AppState& app){
    ImGui::Begin("Mission Config / Inspector");
    const float pad = ImGui::GetStyle().WindowPadding.x + ImGui::GetStyle().ScrollbarSize + 8.0f;
    ImGui::BeginChild("inspector_scroll", ImVec2(0,0), false, ImGuiWindowFlags_AlwaysVerticalScrollbar);
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(8,6));

    if(ImGui::CollapsingHeader("Mission Config", ImGuiTreeNodeFlags_DefaultOpen)){
        fieldNote("Mission metadata and global inspection. This does not change physics unless you edit segment parameters.");
        if(ImGui::BeginTable("mission_cfg", 2, ImGuiTableFlags_SizingStretchProp|ImGuiTableFlags_RowBg|ImGuiTableFlags_BordersInnerV)){
            ImGui::TableSetupColumn("Field", ImGuiTableColumnFlags_WidthStretch, 0.42f);
            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch, 0.58f);
            bool changed = false;
            changed |= inputTextField("Mission Name", app.mission.name, "Mission Name: Human-readable label for this mission file. Example: 'LEO to GEO Hohmann'.");
            ImGui::TableNextRow(); ImGui::TableSetColumnIndex(0); ImGui::AlignTextToFramePadding(); ImGui::TextWrapped("Description");
            tip("Description: Optional notes about assumptions, frame, date, or intent. Helpful for beginners when reopening files.");
            ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-FLT_MIN);
            char d[1024]; std::snprintf(d,sizeof(d),"%s",app.mission.description.c_str());
            if(ImGui::InputTextMultiline("##Description",d,sizeof(d),ImVec2(-FLT_MIN,72))){ app.mission.description=d; changed=true; }
            tip("Description: Optional notes. Example: 'ISS-like LEO with J2/J4 and drag'.");
            ImGui::TableNextRow(); ImGui::TableSetColumnIndex(0); ImGui::TextWrapped("Status"); ImGui::TableSetColumnIndex(1);
            ImGui::TextWrapped("%s", app.status.c_str());
            tip("Status: Latest workbench message. Errors appear here and in Console tab.");
            if(changed) app.dirty=true;
            ImGui::EndTable();
        }
        ImGui::Dummy(ImVec2(0,4));
    }

    ImGui::Dummy(ImVec2(0,2));
    if(app.selectedSegment<0 || app.selectedSegment>=(int)app.mission.segments.size()){
        ImGui::TextWrapped("Select a segment from Segments / Plots to inspect and edit parameters.");
        fieldNote("Tip: Start with +Initial, then +Prop. For transfers, add +Imp or +Burn and optionally +Tgt.");
        ImGui::PopStyleVar();
        ImGui::EndChild();
        ImGui::End();
        return;
    }

    auto& seg = app.mission.segments[app.selectedSegment];
    if(ImGui::CollapsingHeader("Segment Config", ImGuiTreeNodeFlags_DefaultOpen)){
        if(ImGui::BeginTable("seg_cfg",2,ImGuiTableFlags_SizingStretchProp|ImGuiTableFlags_RowBg|ImGuiTableFlags_BordersInnerV)){
            ImGui::TableSetupColumn("Field", ImGuiTableColumnFlags_WidthStretch, 0.42f);
            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch, 0.58f);
            bool changed=false;
            changed |= inputTextField("Segment Name", seg.name, "Segment Name: Friendly label. Example: 'LEO Coast', 'TMI Burn', 'Target Periapsis'.");
            ImGui::TableNextRow(); ImGui::TableSetColumnIndex(0); ImGui::TextWrapped("Segment Type"); tip("Segment Type: Defines behavior. Initial State sets state; Propagate advances time; Impulse/Finite Burn change velocity; Targeter solves a variable.");
            ImGui::TableSetColumnIndex(1); ImGui::TextWrapped("%s", segmentType(seg.payload).c_str());
            ImGui::TableNextRow(); ImGui::TableSetColumnIndex(0); ImGui::TextWrapped("Segment ID"); tip("Segment ID: Stable internal identifier used by persistence and mission execution trace.");
            ImGui::TableSetColumnIndex(1); ImGui::TextWrapped("%s", seg.id.c_str());
            if(changed) app.dirty=true;
            ImGui::EndTable();
        }
    }

    bool changed=false;
    if(ImGui::CollapsingHeader("Parameters", ImGuiTreeNodeFlags_DefaultOpen)){
        ImGui::BeginChild("params_detail", ImVec2(0, std::max(260.0f, ImGui::GetContentRegionAvail().y - pad)), true, ImGuiWindowFlags_AlwaysVerticalScrollbar);
        if(ImGui::BeginTable("params_tbl2",2,ImGuiTableFlags_SizingStretchProp|ImGuiTableFlags_RowBg|ImGuiTableFlags_BordersInnerV|ImGuiTableFlags_PadOuterX)){
            ImGui::TableSetupColumn("Parameter", ImGuiTableColumnFlags_WidthStretch, 0.45f);
            ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch, 0.55f);
            std::visit([&](auto& p){
                using T=std::decay_t<decltype(p)>;
                if constexpr(std::is_same_v<T,InitialState>){
                    changed|=inputDoubleField("Epoch", p.epochTdbSeconds, "s TDB", "Epoch [s TDB]: Mission time in Barycentric Dynamical Time seconds. This sets the reference time for the initial state. Example: 0.0. Changing it shifts the whole timeline.", "%.9g");
                    changed|=inputTextField("Center Body", p.center, "Center Body: Central body/origin for state and propagation (e.g., Earth, Moon, Sun). Use Earth for LEO/GEO, Sun for heliocentric transfers.");
                    changed|=inputTextField("Reference Frame", p.frame, "Reference Frame: Coordinate frame for state vectors. Common: J2000 (inertial), EarthFixed/ECEF (rotating Earth), or model-specific frames. J2000 is typical for orbit design.");
                    changed|=inputDoubleField("Position X", p.xMeters, "m", "Position X [m]: Cartesian X component of spacecraft position from center body in selected frame. LEO radius magnitude is ~6.7e6 m.", "%.9g");
                    changed|=inputDoubleField("Position Y", p.yMeters, "m", "Position Y [m]: Cartesian Y position component. Together with X,Z defines orbit size/orientation.", "%.9g");
                    changed|=inputDoubleField("Position Z", p.zMeters, "m", "Position Z [m]: Cartesian Z position component. Nonzero Z with X/Y can create inclination/out-of-plane motion.", "%.9g");
                    changed|=inputDoubleField("Velocity VX", p.vxMetersPerSecond, "m/s", "Velocity VX [m/s]: X component of inertial velocity. LEO speed is ~7.7 km/s (7700 m/s). Small changes strongly affect orbit shape.", "%.9g");
                    changed|=inputDoubleField("Velocity VY", p.vyMetersPerSecond, "m/s", "Velocity VY [m/s]: Y component of velocity. Combined magnitude and direction determine energy and orbit orientation.", "%.9g");
                    changed|=inputDoubleField("Velocity VZ", p.vzMetersPerSecond, "m/s", "Velocity VZ [m/s]: Z component of velocity. Controls out-of-plane motion/inclination effects.", "%.9g");
                    changed|=inputDoubleField("Spacecraft Mass", p.massKilograms, "kg", "Spacecraft Mass [kg]: Total vehicle mass. Must be > 0. Mass affects finite burns and propellant depletion; impulsive burns use Isp and rocket equation.", "%.6g");
                    fieldNote("State sanity: LEO ~ x=6.778e6 m, vy=7.67e3 m/s. Keep mass > 0 and position non-zero.");
                } else if constexpr(std::is_same_v<T,Propagate>){
                    changed|=inputDoubleField("Duration", p.durationSeconds, "s", "Duration [s]: How long to propagate. 3600 s = 1 hour, 5400 s ~ one LEO orbit. Positive propagates forward. Too large with tight tolerances can be slow.", "%.9g");
                    changed|=inputTextField("Dynamics Model", p.dynamicsId, "Dynamics Model: Force model ID (e.g., point_mass/Earth, j2_j4/Earth, earth_moon_cr3bp). Controls which physics are applied. CR3BP uses synodic multi-body dynamics.");
                    changed|=inputTextField("Integrator", p.integrator, "Integrator: Numerical method. dopri54 (Dormand-Prince 5(4)) is fast/general; pd78 (Prince-Dormand 7(8)) is higher-order, often better for high accuracy/long arcs.");
                    changed|=inputDoubleField("Relative Tolerance", p.relativeTolerance, "", "Relative Tolerance [-]: Adaptive error control relative to state magnitude. Typical 1e-9 to 1e-12. Smaller = more accurate but slower.", "%.3e");
                    changed|=inputDoubleField("Absolute Pos Tol", p.absolutePositionToleranceMeters, "m", "Absolute Position Tolerance [m]: Floor for position error control. Typical 1e-3 to 1e-6 m depending on precision needs.", "%.3e");
                    changed|=inputDoubleField("Absolute Vel Tol", p.absoluteVelocityToleranceMetersPerSecond, "m/s", "Absolute Velocity Tolerance [m/s]: Floor for velocity error control. Typical 1e-6 to 1e-9 m/s.", "%.3e");
                    changed|=inputDoubleField("Absolute Mass Tol", p.absoluteMassToleranceKilograms, "kg", "Absolute Mass Tolerance [kg]: Floor for mass state error during burns/mass flow. Typical 1e-6 to 1e-9 kg.", "%.3e");
                    changed|=inputDoubleField("Initial Step", p.initialStepSeconds, "s", "Initial Step [s]: First adaptive step guess. Typical 1-60 s. Integrator will adjust automatically.", "%.6g");
                    changed|=inputDoubleField("Minimum Step", p.minimumStepSeconds, "s", "Minimum Step [s]: Smallest allowed adaptive step. Too small can cause slow/stuck runs; too large can miss dynamics. Typical 1e-6 to 1e-3 s.", "%.3e");
                    changed|=inputDoubleField("Maximum Step", p.maximumStepSeconds, "s", "Maximum Step [s]: Largest allowed step. Limits how far integrator can jump. Typical 10-900 s for LEO.", "%.6g");
                    changed|=inputIntField("Maximum Steps", p.maximumSteps, "count", "Maximum Steps [count]: Safety cap on accepted+rejected integration steps. Typical 10,000-200,000. Increase for long/high-accuracy runs.");
                    changed|=checkboxField("Enable Atmospheric Drag", p.dragEnabled, "Enable Atmospheric Drag: Applies drag force model when atmosphere is available. Important in low LEO (<~600 km); usually negligible in GEO/deep space.");
                    changed|=checkboxField("Enable Solar Radiation Pressure", p.srpEnabled, "Enable Solar Radiation Pressure (SRP): Applies cannonball SRP with eclipse/shadow model. Matters for high area-to-mass, GEO, or sensitive trajectories.");
                    changed|=inputDoubleField("Drag Cd", p.spacecraftCd, "", "Drag Coefficient Cd [-]: Aerodynamic drag coefficient. Typical spacecraft 2.0-2.2. Higher Cd increases drag deceleration and orbit decay.", "%.6g");
                    changed|=inputDoubleField("Drag Area", p.dragAreaM2, "m^2", "Drag Area [m^2]: Cross-sectional area exposed to atmosphere. Larger area increases drag. Typical smallsat 0.1-10 m^2 depending on configuration.", "%.6g");
                    changed|=inputDoubleField("SRP Cr", p.spacecraftCr, "", "Reflectivity Coefficient Cr [-]: 1.0 absorbing, ~1.3-1.8 typical mixed/reflective. Higher Cr increases SRP acceleration.", "%.6g");
                    changed|=inputDoubleField("SRP Area", p.srpAreaM2, "m^2", "SRP Area [m^2]: Sun-facing area for solar pressure. Larger area increases SRP effect, especially with low mass.", "%.6g");
                    changed|=inputTextField("Atmosphere Model", p.atmosphereModel, "Atmosphere Model: us76 (U.S. Standard Atmosphere 1976) or exp (exponential reference). us76 is more realistic; exp is simple/fast.");
                    fieldNote("Propagation tip: start with dopri54, rtol 1e-10, max step 60-300 s for LEO; tighten only if needed.");
                } else if constexpr(std::is_same_v<T,Impulse>){
                    changed|=inputTextField("Delta-V Frame", p.frame, "Delta-V Frame: Frame for DV components (usually J2000/inertial). DV is applied as a vector in this frame at maneuver time.");
                    changed|=inputDoubleField("Delta-V X", p.dvxMetersPerSecond, "m/s", "Delta-V X [m/s]: X component of impulsive velocity change. Typical LEO maneuvers 1-100 m/s; Hohmann transfers can be km/s scale.", "%.9g");
                    changed|=inputDoubleField("Delta-V Y", p.dvyMetersPerSecond, "m/s", "Delta-V Y [m/s]: Y component of impulsive Δv. Direction matters: along-track changes energy/period strongly.", "%.9g");
                    changed|=inputDoubleField("Delta-V Z", p.dvzMetersPerSecond, "m/s", "Delta-V Z [m/s]: Z component of impulsive Δv. Often used for plane changes; plane changes are expensive at high speed.", "%.9g");
                    changed|=inputDoubleField("Specific Impulse Isp", p.specificImpulseSeconds, "s", "Specific Impulse Isp [s]: Engine efficiency. Chemical ~280-320 s, storable ~220-300 s, electric 1500-3000+ s. Higher Isp uses less propellant for same Δv.", "%.6g");
                    const double dv = std::sqrt(p.dvxMetersPerSecond*p.dvxMetersPerSecond + p.dvyMetersPerSecond*p.dvyMetersPerSecond + p.dvzMetersPerSecond*p.dvzMetersPerSecond);
                    ImGui::TableNextRow(); ImGui::TableSetColumnIndex(0); ImGui::TextWrapped("Delta-V Magnitude"); tip("Delta-V Magnitude [m/s]: sqrt(dvx^2+dvy^2+dvz^2). Useful for quick maneuver sizing.");
                    ImGui::TableSetColumnIndex(1); ImGui::Text("%.6g [m/s]", dv);
                } else if constexpr(std::is_same_v<T,FiniteBurn>){
                    changed|=inputDoubleField("Thrust", p.thrustNewtons, "N", "Thrust [N]: Engine force magnitude. Small electric thrusters may be 0.01-1 N; chemical engines much larger. Higher thrust changes velocity faster.", "%.9g");
                    changed|=inputDoubleField("Specific Impulse Isp", p.specificImpulseSeconds, "s", "Specific Impulse Isp [s]: Efficiency of thrust. Higher Isp means lower mass flow for same thrust, but often lower thrust in electric systems.", "%.6g");
                    changed|=inputDoubleField("Burn Duration", p.durationSeconds, "s", "Burn Duration [s]: How long thrust is applied. Longer burns produce more Δv but consume more propellant and require integration through burn arc.", "%.9g");
                    changed|=inputTextField("Thrust Frame", p.frame, "Thrust Frame: Frame used for thrust direction vector. J2000 is common; ensure direction is meaningful in that frame.");
                    changed|=inputDoubleField("Direction X", p.directionX, "", "Direction X [-]: X component of thrust direction vector. Vector is normalized internally. Example along +X: (1,0,0).", "%.9g");
                    changed|=inputDoubleField("Direction Y", p.directionY, "", "Direction Y [-]: Y component of thrust direction vector. Use with X,Z to set steering.", "%.9g");
                    changed|=inputDoubleField("Direction Z", p.directionZ, "", "Direction Z [-]: Z component of thrust direction vector. Nonzero Z gives out-of-plane thrust component.", "%.9g");
                    fieldNote("Finite burn tip: verify mass decreases and trajectory curves smoothly. For long burns, reduce max step if needed.");
                } else if constexpr(std::is_same_v<T,Targeter>){
                    changed|=inputTextField("Objective", p.objective, "Objective: Quantity to drive to target (e.g., radius_m, vx_mps, etc. as supported by core objective evaluator). Residual = achieved - target.");
                    changed|=inputTextField("Variable", p.variable, "Variable: Parameter the targeter adjusts (e.g., dvx_mps, dvy_mps, duration_s depending on preceding segment/support). Choose one variable per targeter.");
                    changed|=inputDoubleField("Target Value", p.targetValue, "objective units", "Target Value [objective units]: Desired objective value. Example radius_m target 6,778,000 m for ~400 km LEO radius.", "%.9g");
                    changed|=inputDoubleField("Tolerance", p.tolerance, "objective units", "Tolerance [objective units]: Convergence threshold on |residual|. Smaller is stricter; too small may not converge. Typical 1e-3 to 1e2 depending on objective.", "%.3e");
                    changed|=inputIntField("Max Iterations", p.maximumIterations, "count", "Max Iterations [count]: Maximum correction attempts. Typical 10-50. More iterations can help, but bad setup may still diverge.");
                    changed|=inputDoubleField("Perturbation", p.perturbation, "variable units", "Perturbation [variable units]: Initial finite difference/seed step for secant method. Too small causes numerical noise; too large can overshoot. Typical 1e-4 to 1.0 depending on variable scale.", "%.3e");
                    fieldNote("Targeter tip: set a good initial guess in the preceding adjustable segment. Inspect Convergence tab after run.");
                }
            }, seg.payload);
            ImGui::EndTable();
        }
        if(ImGui::Button("Delete Segment", ImVec2(-FLT_MIN,0))){
            app.mission.segments.erase(app.mission.segments.begin()+app.selectedSegment);
            app.selectedSegment=-1; app.dirty=true;
            ImGui::EndChild();
            ImGui::PopStyleVar();
            ImGui::EndChild();
            ImGui::End();
            return;
        }
        tip("Delete Segment: Removes selected segment from mission. This cannot be undone except by reloading a saved file.");
        ImGui::EndChild();
    }

    ImGui::PopStyleVar();
    ImGui::EndChild();
    ImGui::End();
}

void buildDockLayout(ImGuiID dockspace_id, const ImGuiViewport* viewport){
    ImGui::DockBuilderRemoveNode(dockspace_id);
    ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dockspace_id, viewport->WorkSize);
    // Target horizontal split: 22% leftFar, 18% leftInner, 34% center, 26% right.
    ImGuiID main = dockspace_id;
    ImGuiID leftFar = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, 0.22f, nullptr, &main);           // 22%
    ImGuiID right = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, 0.333333f, nullptr, &main);         // 26/78 ~= 33.33%
    ImGuiID leftInner = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, 0.346154f, nullptr, &main);      // 18/52 ~= 34.615%
    ImGuiID bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, 0.30f, nullptr, &main);            // bottom of 34% center
    ImGui::DockBuilderDockWindow("Iterations Control / Function Values", leftFar);
    ImGui::DockBuilderDockWindow("Segments / Plots", leftInner);
    ImGui::DockBuilderDockWindow("3D Graphics", main);
    ImGui::DockBuilderDockWindow("Console / Porkchop / Convergence", bottom);
    ImGui::DockBuilderDockWindow("Mission Config / Inspector", right);
    ImGui::DockBuilderFinish(dockspace_id);
}

} // namespace

int main(int,char**){
    if(!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,4); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,5);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_VISIBLE, GLFW_TRUE);
    glfwWindowHint(GLFW_FOCUSED, GLFW_TRUE);
    GLFWwindow* window = glfwCreateWindow(1700, 980, "Apogee Workbench", nullptr, nullptr);
    if(!window){ glfwTerminate(); return 1; }
    glfwSetWindowPos(window, 100, 100);
    glfwShowWindow(window);
    glfwFocusWindow(window);
    glfwMakeContextCurrent(window); glfwSwapInterval(1);
    glfwSetWindowPos(window, 100, 100);
    // WSLg can initially map windows at extreme negative coordinates; clamp to a visible position.
    for (int i = 0; i < 20; ++i) {
        int wx = 0, wy = 0;
        glfwGetWindowPos(window, &wx, &wy);
        if (wx < -1000 || wy < -1000) glfwSetWindowPos(window, 100, 100);
        glfwPollEvents();
        glfwSwapBuffers(window);
    }
    if(!gladLoadGL((GLADloadfunc)glfwGetProcAddress)){ std::fprintf(stderr,"GLAD init failed\n"); return 1; }
    IMGUI_CHECKVERSION(); ImGui::CreateContext(); ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO(); io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding=0; style.FrameRounding=2; style.GrabRounding=2; style.TabRounding=2; style.ScrollbarRounding=2;
    style.Colors[ImGuiCol_WindowBg]=ImVec4(0.05f,0.06f,0.07f,1.0f);
    style.Colors[ImGuiCol_ChildBg]=ImVec4(0.05f,0.06f,0.07f,1.0f);
    style.Colors[ImGuiCol_Border]=ImVec4(0.22f,0.24f,0.28f,1.0f);
    style.Colors[ImGuiCol_TitleBgActive]=ImVec4(0.11f,0.20f,0.30f,1.0f);
    style.Colors[ImGuiCol_Header]=ImVec4(0.14f,0.26f,0.38f,1.0f);
    style.Colors[ImGuiCol_Button]=ImVec4(0.16f,0.28f,0.40f,1.0f);
    style.Colors[ImGuiCol_ButtonHovered]=ImVec4(0.22f,0.36f,0.50f,1.0f);
    style.Colors[ImGuiCol_TabSelected]=ImVec4(0.18f,0.32f,0.45f,1.0f);
    ImPlot::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window,true);
    ImGui_ImplOpenGL3_Init("#version 450");

    AppState app; initRender(app.render); app.mission.name="Untitled Mission"; app.console.push_back("Workbench ready. No demo simulation loaded.");
    bool firstFrame=true;
    while(!glfwWindowShouldClose(window)){
        glfwPollEvents();
        ImGui_ImplOpenGL3_NewFrame(); ImGui_ImplGlfw_NewFrame(); ImGui::NewFrame();
        ImGuiViewport* vp = ImGui::GetMainViewport();
        const float menuH = drawMainMenuBar(app, window);
        const float toolbarH = 38.0f;
        drawTopToolbar(app, menuH, toolbarH);

        // DockSpace host is explicitly below menu bar + toolbar to guarantee no overlap.
        ImVec2 hostPos = ImVec2(vp->Pos.x, vp->Pos.y + menuH + toolbarH);
        ImVec2 hostSize = ImVec2(vp->Size.x, std::max(1.0f, vp->Size.y - menuH - toolbarH));
        ImGui::SetNextWindowPos(hostPos); ImGui::SetNextWindowSize(hostSize); ImGui::SetNextWindowViewport(vp->ID);
        ImGuiWindowFlags host_flags = ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoCollapse |
                                      ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoBringToFrontOnFocus |
                                      ImGuiWindowFlags_NoNavFocus;
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::Begin("DockHost", nullptr, host_flags); ImGui::PopStyleVar(3);
        ImGuiID dockspace_id = ImGui::GetID("MyDockspace");
        if (firstFrame) {
            ImGui::DockBuilderRemoveNode(dockspace_id);
            ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
            ImGui::DockBuilderSetNodeSize(dockspace_id, hostSize);
            ImGuiID mainId = dockspace_id;
            ImGuiID leftFar = ImGui::DockBuilderSplitNode(mainId, ImGuiDir_Left, 0.22f, nullptr, &mainId);
            ImGuiID right = ImGui::DockBuilderSplitNode(mainId, ImGuiDir_Right, 0.333333f, nullptr, &mainId);
            ImGuiID leftInner = ImGui::DockBuilderSplitNode(mainId, ImGuiDir_Left, 0.346154f, nullptr, &mainId);
            ImGuiID bottom = ImGui::DockBuilderSplitNode(mainId, ImGuiDir_Down, 0.30f, nullptr, &mainId);
            ImGui::DockBuilderDockWindow("Iterations Control / Function Values", leftFar);
            ImGui::DockBuilderDockWindow("Segments / Plots", leftInner);
            ImGui::DockBuilderDockWindow("3D Graphics", mainId);
            ImGui::DockBuilderDockWindow("Console / Porkchop / Convergence", bottom);
            ImGui::DockBuilderDockWindow("Mission Config / Inspector", right);
            ImGui::DockBuilderFinish(dockspace_id);
            firstFrame = false;
        }
        ImGui::DockSpace(dockspace_id, ImVec2(0,0), ImGuiDockNodeFlags_PassthruCentralNode);
        ImGui::End();

        handleShortcuts(app, window);
        handleDialogs(app);
        pollRun(app); pollPorkchop(app);
        drawIterations(app);
        drawSegments(app);
        drawViewport(app);
        drawBottomPanels(app);
        drawInspector(app);

        ImGui::Render();
        int dw,dh; glfwGetFramebufferSize(window,&dw,&dh); glViewport(0,0,dw,dh);
        glDisable(GL_DEPTH_TEST); glClearColor(0.02f,0.02f,0.03f,1.0f); glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    ImGui_ImplOpenGL3_Shutdown(); ImGui_ImplGlfw_Shutdown(); ImPlot::DestroyContext(); ImGui::DestroyContext();
    glfwDestroyWindow(window); glfwTerminate();
    return 0;
}
