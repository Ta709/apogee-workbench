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

void drawTopBar(AppState& app, GLFWwindow* window){
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos); ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x, 42));
    ImGuiWindowFlags f = ImGuiWindowFlags_NoDocking|ImGuiWindowFlags_NoTitleBar|ImGuiWindowFlags_NoResize|ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_MenuBar;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8,6));
    ImGui::Begin("##TopBar", nullptr, f);
    if(ImGui::BeginMenuBar()){
        if(ImGui::BeginMenu("File")){ if(ImGui::MenuItem("New","Ctrl+N")) app.requestNew=true; if(ImGui::MenuItem("Open...","Ctrl+O")) app.requestOpen=true; if(ImGui::MenuItem("Save","Ctrl+S")){ if(app.filePath){ try{ saveMissionJson(app.mission,*app.filePath); app.dirty=false; app.status="Saved."; }catch(...){} } else app.requestSaveAs=true; } if(ImGui::MenuItem("Save As...")) app.requestSaveAs=true; ImGui::Separator(); if(ImGui::MenuItem("Exit","Ctrl+Q")) glfwSetWindowShouldClose(window,GLFW_TRUE); ImGui::EndMenu(); }
        if(ImGui::BeginMenu("Run")){ if(ImGui::MenuItem("Execute","F5")) startRun(app); if(ImGui::MenuItem("Porkchop")) startPorkchop(app); ImGui::EndMenu(); }
        if(ImGui::BeginMenu("View")){ ImGui::MenuItem("Rotating frame",nullptr,&app.camera.rotatingFrame); ImGui::EndMenu(); }
        if(ImGui::BeginMenu("Help")){ if(ImGui::MenuItem("About")) app.showAbout=true; ImGui::EndMenu(); }
        ImGui::EndMenuBar();
    }
    ImGui::SetCursorPosY(8);
    if(ImGui::Button("Execute")) startRun(app); ImGui::SameLine();
    ImGui::SetNextItemWidth(260); ImGui::InputTextWithHint("##cmd","Command search...", app.commandBuf, sizeof(app.commandBuf)); ImGui::SameLine();
    ImGui::TextDisabled("Time Zoom"); ImGui::SameLine();
    static float timeZoom=1.0f; ImGui::SetNextItemWidth(160); ImGui::SliderFloat("##tz",&timeZoom,0.1f,10.0f,"%.2fx"); ImGui::SameLine();
    ImGui::TextDisabled("| Frame: %s", app.camera.rotatingFrame?"CR3BP rotating":"Inertial/J2000");
    ImGui::End();
    ImGui::PopStyleVar();
}

void drawIterations(AppState& app){
    ImGui::Begin("Iterations Control / Function Values");
    ImGui::TextDisabled("ITERATIONS CONTROL"); ImGui::Separator();
    if(app.run.running.load()) ImGui::TextColored(ImVec4(1,0.8f,0.2f,1),"Running mission...");
    else if(ImGui::Button("Run Mission", ImVec2(-1,0))) startRun(app);
    if(ImGui::Button("Compute Porkchop", ImVec2(-1,0))) startPorkchop(app);
    ImGui::Separator(); ImGui::TextDisabled("FUNCTION VALUES");
    if(app.run.result){
        ImGui::TextWrapped("Samples: %zu", app.run.result->samples.size());
        ImGui::TextWrapped("Accepted: %zu", app.run.result->statistics.accepted_steps);
        ImGui::TextWrapped("Rejected: %zu", app.run.result->statistics.rejected_steps);
        ImGui::TextWrapped("Deriv evals: %zu", app.run.result->statistics.derivative_evaluations);
        ImGui::TextWrapped("Events: %zu", app.run.result->events.size());
    } else {
        ImGui::TextWrapped("No run data. Execute mission to populate values.");
    }
    ImGui::End();
}

void drawSegments(AppState& app){
    ImGui::Begin("Segments / Plots");
    ImGui::TextDisabled("SEGMENTS"); ImGui::Separator();
    if(ImGui::SmallButton("+Initial")) addSegment(app, InitialState{}); ImGui::SameLine();
    if(ImGui::SmallButton("+Prop")) addSegment(app, Propagate{}); ImGui::SameLine();
    if(ImGui::SmallButton("+Imp")) addSegment(app, Impulse{});
    ImGui::SameLine();
    if(ImGui::SmallButton("+Burn")) addSegment(app, FiniteBurn{});
    ImGui::SameLine();
    if(ImGui::SmallButton("+Tgt")) addSegment(app, Targeter{});
    ImGui::BeginChild("seglist", ImVec2(0,180), true);
    for(int i=0;i<(int)app.mission.segments.size();++i){
        auto& s=app.mission.segments[i];
        bool sel = app.selectedSegment==i;
        bool hasRun = app.run.result && !app.run.result->samples.empty();
        ImVec4 dot = sel?ImVec4(0.3f,0.8f,1,1):(hasRun?ImVec4(0.35f,0.95f,0.45f,1):ImVec4(0.8f,0.75f,0.25f,1));
        ImGui::TextColored(dot, "●"); ImGui::SameLine();
        std::string label = std::to_string(i+1)+". "+segmentType(s.payload)+" - "+s.name;
        if(ImGui::Selectable(label.c_str(), sel, ImGuiSelectableFlags_None, ImVec2(0,0))) app.selectedSegment=i;
    }
    ImGui::EndChild();
    ImGui::Separator(); ImGui::TextDisabled("PLOTS");
    if(!app.plotT.empty() && ImPlot::BeginPlot("Quick Telemetry", ImVec2(-1,160))){
        ImPlot::SetupAxes("t (s)", "km / km/s");
        ImPlot::PlotLine("Radius (km)", app.plotT.data(), app.plotR.data(), (int)app.plotT.size());
        ImPlot::PlotLine("Speed (km/s)", app.plotT.data(), app.plotV.data(), (int)app.plotT.size());
        ImPlot::EndPlot();
    } else { ImGui::TextWrapped("No telemetry."); }
    ImGui::End();
}

void drawViewport(AppState& app){
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0,0,0,1));
    ImGui::Begin("3D Graphics");
    ImGui::PopStyleColor();
    ImGui::TextDisabled("Frame: %s", app.camera.rotatingFrame?"CR3BP rotating":"Inertial"); ImGui::SameLine();
    ImGui::Checkbox("Rotating", &app.camera.rotatingFrame);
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
    ImGui::End();
}

void drawBottomPanels(AppState& app){
    ImGui::Begin("Console / Porkchop / Convergence");
    if(ImGui::BeginTabBar("bottom")){
        if(ImGui::BeginTabItem("Console")){
            ImGui::BeginChild("consolelog", ImVec2(0,0), true);
            for(const auto& l: app.console) ImGui::TextWrapped("%s", l.c_str());
            if(ImGui::GetScrollY() >= ImGui::GetScrollMaxY()) ImGui::SetScrollHereY(1.0f);
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        if(ImGui::BeginTabItem("Porkchop")){
            ImGui::SetNextItemWidth(100); ImGui::InputInt("DepN",&app.pork.depN); ImGui::SameLine();
            ImGui::SetNextItemWidth(100); ImGui::InputInt("ArrN",&app.pork.arrN); ImGui::SameLine();
            ImGui::SetNextItemWidth(120); ImGui::InputDouble("Dep0d",&app.pork.dep0,0,0,"%.1f"); ImGui::SameLine();
            ImGui::SetNextItemWidth(120); ImGui::InputDouble("Arr0d",&app.pork.arr0,0,0,"%.1f");
            if(!app.pork.running.load() && ImGui::Button("Compute")) startPorkchop(app);
            if(app.pork.running.load()) { ImGui::SameLine(); ImGui::TextColored(ImVec4(1,0.8f,0.2f,1),"Computing..."); }
            if(app.pork.has && !app.pork.heat.empty()){
                static ImPlotColormap map = ImPlotColormap_Viridis;
                ImPlot::PushColormap(map);
                if(ImPlot::BeginPlot("Delta-V Porkchop (m/s)", ImVec2(-1,260))){
                    ImPlot::SetupAxes("Arrival sample","Departure sample");
                    ImPlot::PlotHeatmap("dv", app.pork.heat.data(), (int)app.pork.result.departure_count, (int)app.pork.result.arrival_count, app.pork.minDV, app.pork.maxDV, nullptr, ImPlotPoint(0,0), ImPlotPoint((double)app.pork.result.arrival_count,(double)app.pork.result.departure_count));
                    if(ImPlot::IsPlotHovered() && ImGui::IsMouseClicked(0)){
                        ImPlotPoint p = ImPlot::GetPlotMousePos();
                        int a = std::clamp((int)p.x, 0, (int)app.pork.result.arrival_count-1);
                        int d = std::clamp((int)p.y, 0, (int)app.pork.result.departure_count-1);
                        app.pork.selDep=d; app.pork.selArr=a; applyPorkchopSelection(app);
                    }
                    ImPlot::EndPlot();
                }
                ImPlot::ColormapScale("m/s", app.pork.minDV, app.pork.maxDV, ImVec2(60,260));
                ImPlot::PopColormap();
                if(app.pork.selDep>=0) ImGui::TextWrapped("Selected dep=%d arr=%d", app.pork.selDep, app.pork.selArr);
            } else {
                ImGui::TextWrapped("No porkchop computed. Set departure/arrival windows and click Compute.");
            }
            if(!app.pork.error.empty()) ImGui::TextColored(ImVec4(1,0.4f,0.4f,1),"%s", app.pork.error.c_str());
            ImGui::EndTabItem();
        }
        if(ImGui::BeginTabItem("Convergence")){
            if(app.run.result && !app.run.result->targeterHistory.empty()){
                std::vector<double> xs, ys;
                for(const auto& h: app.run.result->targeterHistory){ xs.push_back((double)h.iteration); ys.push_back(std::abs(h.residual)); }
                if(ImPlot::BeginPlot("Targeter Residual Norm", ImVec2(-1,-1))){
                    ImPlot::SetupAxes("Iteration","|Residual|");
                    ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
                    ImPlot::PlotLine("residual", xs.data(), ys.data(), (int)xs.size());
                    ImPlot::PlotScatter("residual pts", xs.data(), ys.data(), (int)xs.size());
                    ImPlot::EndPlot();
                }
            } else {
                ImGui::TextWrapped("No targeter convergence history. Run a mission with a Targeter segment.");
            }
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::End();
}

bool inputD(const char* label,double& v,const char* fmt="%.6g"){ ImGui::SetNextItemWidth(-FLT_MIN); return ImGui::InputDouble(label,&v,0,0,fmt); }

void drawInspector(AppState& app){
    ImGui::Begin("Mission Config / Inspector");
    if(ImGui::CollapsingHeader("Mission Config", ImGuiTreeNodeFlags_DefaultOpen)){
        char n[256]; std::snprintf(n,sizeof(n),"%s",app.mission.name.c_str()); ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Name",n,sizeof(n))){ app.mission.name=n; app.dirty=true; }
        char d[1024]; std::snprintf(d,sizeof(d),"%s",app.mission.description.c_str()); ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputTextMultiline("Description",d,sizeof(d),ImVec2(-FLT_MIN,60))){ app.mission.description=d; app.dirty=true; }
    }
    if(app.selectedSegment<0 || app.selectedSegment>=(int)app.mission.segments.size()){ ImGui::TextWrapped("Select a segment from Segments / Plots."); ImGui::End(); return; }
    auto& seg = app.mission.segments[app.selectedSegment];
    if(ImGui::CollapsingHeader("Segment Config", ImGuiTreeNodeFlags_DefaultOpen)){
        char nameBuf[256]; std::snprintf(nameBuf,sizeof(nameBuf),"%s",seg.name.c_str()); ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Segment Name",nameBuf,sizeof(nameBuf))){ seg.name=nameBuf; app.dirty=true; }
        ImGui::TextWrapped("Type: %s", segmentType(seg.payload).c_str());
        ImGui::TextWrapped("ID: %s", seg.id.c_str());
    }
    bool changed=false;
    if(ImGui::CollapsingHeader("Parameters", ImGuiTreeNodeFlags_DefaultOpen)){
        ImGui::BeginChild("params", ImVec2(0,0), false, ImGuiWindowFlags_AlwaysVerticalScrollbar);
        std::visit([&](auto& p){
            using T=std::decay_t<decltype(p)>;
            if constexpr(std::is_same_v<T,InitialState>){
                changed|=inputD("Epoch TDB (s)",p.epochTdbSeconds); char c[64],f[64]; std::snprintf(c,sizeof(c),"%s",p.center.c_str()); std::snprintf(f,sizeof(f),"%s",p.frame.c_str());
                ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Center",c,sizeof(c))){p.center=c;changed=true;} ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Frame",f,sizeof(f))){p.frame=f;changed=true;}
                changed|=inputD("X (m)",p.xMeters); changed|=inputD("Y (m)",p.yMeters); changed|=inputD("Z (m)",p.zMeters);
                changed|=inputD("VX (m/s)",p.vxMetersPerSecond); changed|=inputD("VY (m/s)",p.vyMetersPerSecond); changed|=inputD("VZ (m/s)",p.vzMetersPerSecond);
                changed|=inputD("Mass (kg)",p.massKilograms);
            } else if constexpr(std::is_same_v<T,Propagate>){
                changed|=inputD("Duration (s)",p.durationSeconds); char dyn[128], integ[32], atm[32]; std::snprintf(dyn,sizeof(dyn),"%s",p.dynamicsId.c_str()); std::snprintf(integ,sizeof(integ),"%s",p.integrator.c_str()); std::snprintf(atm,sizeof(atm),"%s",p.atmosphereModel.c_str());
                ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Dynamics",dyn,sizeof(dyn))){p.dynamicsId=dyn;changed=true;}
                ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Integrator (dopri54/pd78)",integ,sizeof(integ))){p.integrator=integ;changed=true;}
                changed|=inputD("Rel tol",p.relativeTolerance,"%.3e"); changed|=inputD("Abs pos (m)",p.absolutePositionToleranceMeters,"%.3e"); changed|=inputD("Abs vel (m/s)",p.absoluteVelocityToleranceMetersPerSecond,"%.3e");
                changed|=inputD("Min step (s)",p.minimumStepSeconds,"%.3e"); changed|=inputD("Max step (s)",p.maximumStepSeconds); ImGui::SetNextItemWidth(-FLT_MIN); changed|=ImGui::InputInt("Max steps",&p.maximumSteps);
                changed|=ImGui::Checkbox("Drag enabled",&p.dragEnabled); ImGui::SameLine(); changed|=ImGui::Checkbox("SRP enabled",&p.srpEnabled);
                changed|=inputD("Cd",p.spacecraftCd); changed|=inputD("Drag area (m2)",p.dragAreaM2); changed|=inputD("Cr",p.spacecraftCr); changed|=inputD("SRP area (m2)",p.srpAreaM2);
                ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Atmosphere (us76/exp)",atm,sizeof(atm))){p.atmosphereModel=atm;changed=true;}
            } else if constexpr(std::is_same_v<T,Impulse>){
                char f[64]; std::snprintf(f,sizeof(f),"%s",p.frame.c_str()); ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Frame",f,sizeof(f))){p.frame=f;changed=true;}
                changed|=inputD("DVX (m/s)",p.dvxMetersPerSecond); changed|=inputD("DVY (m/s)",p.dvyMetersPerSecond); changed|=inputD("DVZ (m/s)",p.dvzMetersPerSecond); changed|=inputD("Isp (s)",p.specificImpulseSeconds);
            } else if constexpr(std::is_same_v<T,FiniteBurn>){
                changed|=inputD("Thrust (N)",p.thrustNewtons); changed|=inputD("Isp (s)",p.specificImpulseSeconds); changed|=inputD("Duration (s)",p.durationSeconds);
                char f[64]; std::snprintf(f,sizeof(f),"%s",p.frame.c_str()); ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Frame",f,sizeof(f))){p.frame=f;changed=true;}
                changed|=inputD("Dir X",p.directionX); changed|=inputD("Dir Y",p.directionY); changed|=inputD("Dir Z",p.directionZ);
            } else if constexpr(std::is_same_v<T,Targeter>){
                char obj[64], var[64]; std::snprintf(obj,sizeof(obj),"%s",p.objective.c_str()); std::snprintf(var,sizeof(var),"%s",p.variable.c_str());
                ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Objective",obj,sizeof(obj))){p.objective=obj;changed=true;}
                ImGui::SetNextItemWidth(-FLT_MIN); if(ImGui::InputText("Variable",var,sizeof(var))){p.variable=var;changed=true;}
                changed|=inputD("Target value",p.targetValue); changed|=inputD("Tolerance",p.tolerance,"%.3e"); ImGui::SetNextItemWidth(-FLT_MIN); changed|=ImGui::InputInt("Max iterations",&p.maximumIterations); changed|=inputD("Perturbation",p.perturbation,"%.3e");
            }
        }, seg.payload);
        if(ImGui::Button("Delete Segment", ImVec2(-FLT_MIN,0))){ app.mission.segments.erase(app.mission.segments.begin()+app.selectedSegment); app.selectedSegment=-1; app.dirty=true; }
        ImGui::EndChild();
    }
    if(changed) app.dirty=true;
    ImGui::End();
}

void buildDockLayout(ImGuiID dockspace_id, const ImGuiViewport* viewport){
    ImGui::DockBuilderRemoveNode(dockspace_id);
    ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dockspace_id, viewport->WorkSize);
    ImGuiID main = dockspace_id;
    ImGuiID leftFar = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, 0.18f, nullptr, &main);
    ImGuiID leftInner = ImGui::DockBuilderSplitNode(main, ImGuiDir_Left, 0.22f, nullptr, &main);
    ImGuiID right = ImGui::DockBuilderSplitNode(main, ImGuiDir_Right, 0.26f, nullptr, &main);
    ImGuiID bottom = ImGui::DockBuilderSplitNode(main, ImGuiDir_Down, 0.30f, nullptr, &main);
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
    GLFWwindow* window = glfwCreateWindow(1700, 980, "Apogee Workbench Workbench", nullptr, nullptr);
    if(!window){ glfwTerminate(); return 1; }
    glfwMakeContextCurrent(window); glfwSwapInterval(1);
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
        drawTopBar(app, window);
        ImGuiViewport* viewport = ImGui::GetMainViewport();
        ImVec2 hostPos = ImVec2(viewport->WorkPos.x, viewport->WorkPos.y + 42);
        ImVec2 hostSize = ImVec2(viewport->WorkSize.x, viewport->WorkSize.y - 42);
        ImGui::SetNextWindowPos(hostPos); ImGui::SetNextWindowSize(hostSize); ImGui::SetNextWindowViewport(viewport->ID);
        ImGuiWindowFlags host_flags = ImGuiWindowFlags_NoDocking|ImGuiWindowFlags_NoTitleBar|ImGuiWindowFlags_NoCollapse|ImGuiWindowFlags_NoResize|ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoBringToFrontOnFocus|ImGuiWindowFlags_NoNavFocus;
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding,0.0f); ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize,0.0f); ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,ImVec2(0,0));
        ImGui::Begin("DockHost",nullptr,host_flags); ImGui::PopStyleVar(3);
        ImGuiID dockspace_id = ImGui::GetID("MyDockspace");
        if(firstFrame){ buildDockLayout(dockspace_id, viewport); firstFrame=false; }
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
