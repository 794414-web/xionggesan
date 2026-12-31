// Public isolated QNN adapter; disabled by default. Dynamic QAIRT 2.52.1 API; one backend/device, reusable contexts.
// No services, remoteproc/sysfs, firmware, subprocesses, retry or session-reset paths.
#include "qnn_runner.h"
#include "QnnInterface.h"
#include "System/QnnSystemInterface.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::atomic<bool> initialization_attempted{false};
void error_text(char *dst, uint32_t n, const std::string &s) {
  if (dst && n) std::snprintf(dst, n, "%s", s.c_str());
}
void require(bool ok, const std::string &s) { if (!ok) throw std::runtime_error(s); }
void check(Qnn_ErrorHandle_t code, const char *where) {
  if (code != QNN_SUCCESS) throw std::runtime_error(std::string(where) + " QNN error " + std::to_string(code));
}
void log_callback(const char *fmt, QnnLog_Level_t, uint64_t, va_list args) {
  std::fputs("[q8b-qnn] ", stderr); std::vfprintf(stderr, fmt, args); std::fputc('\n', stderr);
}
struct Runtime {
  void *backend_lib=nullptr, *system_lib=nullptr;
  QNN_INTERFACE_VER_TYPE api{};
  QNN_SYSTEM_INTERFACE_VER_TYPE sys{};
  Qnn_LogHandle_t logger=nullptr;
  Qnn_BackendHandle_t backend=nullptr;
  Qnn_DeviceHandle_t device=nullptr;
  std::mutex lock;
  bool failed=false;
  uint32_t graphs=0;
  ~Runtime() {
    if (device && api.deviceFree) { auto e=api.deviceFree(device); if(e) std::fprintf(stderr,"deviceFree error %llu\n",(unsigned long long)e); }
    if (backend && api.backendFree) { auto e=api.backendFree(backend); if(e) std::fprintf(stderr,"backendFree error %llu\n",(unsigned long long)e); }
    if (logger && api.logFree) api.logFree(logger);
    if (system_lib) dlclose(system_lib);
    if (backend_lib) dlclose(backend_lib);
  }
};
struct OwnedTensor {
  std::string name;
  std::vector<uint32_t> dims;
  Qnn_Tensor_t tensor{};
  uint64_t bytes=0;
};
struct Graph {
  Runtime *runtime;
  QnnSystemContext_Handle_t metadata=nullptr;
  Qnn_ContextHandle_t context=nullptr;
  Qnn_GraphHandle_t graph=nullptr;
  // Kept for the whole context lifetime, never a dangling contextCreateFromBinary buffer.
  std::vector<unsigned char> binary;
  std::vector<OwnedTensor> input_owned, output_owned;
  std::vector<Qnn_Tensor_t> inputs, outputs;
  bool counted=false;
  explicit Graph(Runtime *r):runtime(r){}
  Qnn_ErrorHandle_t release() {
    Qnn_ErrorHandle_t result=QNN_SUCCESS;
    if(context) { result=runtime->api.contextFree(context,nullptr); context=nullptr; graph=nullptr; }
    if(metadata) { auto e=runtime->sys.systemContextFree(metadata); metadata=nullptr; if(!result) result=e; }
    if(counted) { --runtime->graphs; counted=false; }
    return result;
  }
  ~Graph() { auto e=release(); if(e) std::fprintf(stderr,"graph cleanup error %llu\n",(unsigned long long)e); }
};
uint64_t bytes_for(uint32_t dtype, uint32_t rank, const uint32_t *dims) {
  uint64_t bytes=dtype==QNN_DATATYPE_UINT_8 ? 1 : dtype==QNN_DATATYPE_FLOAT_16 ? 2 : dtype==QNN_DATATYPE_FLOAT_32 ? 4 : 0;
  require(bytes!=0,"unsupported tensor dtype");
  require(rank<=8 && (rank==0 || dims),"invalid tensor rank/dimensions");
  for(uint32_t i=0;i<rank;++i) {
    require(dims[i]>0 && bytes<=std::numeric_limits<uint32_t>::max()/dims[i],"zero/oversized tensor dimension");
    bytes*=dims[i];
  }
  return bytes;
}
bool same_spec(const Q8bQnnSpec &spec,const OwnedTensor &owned) {
  const auto &t=owned.tensor.v2;
  if(!spec.name || owned.name!=spec.name || spec.dtype!=uint32_t(t.dataType) || spec.rank!=t.rank) return false;
  for(uint32_t i=0;i<spec.rank;++i) if(spec.dims[i]!=owned.dims[i]) return false;
  return true;
}
void copy_tensors(Qnn_Tensor_t *src,uint32_t count,const Q8bQnnSpec *specs,uint32_t expected,
                  bool output,std::vector<OwnedTensor> &owned,std::vector<Qnn_Tensor_t> &flat) {
  require(count==expected && count>0 && src && specs,"tensor count mismatch");
  require(count<=32,"unexpected tensor count");
  owned.resize(count); flat.resize(count);
  std::set<std::string> names, approved;
  for(uint32_t i=0;i<expected;++i) require(specs[i].name && approved.insert(specs[i].name).second,"duplicate approved tensor name");
  for(uint32_t i=0;i<count;++i) {
    require(src[i].version==QNN_TENSOR_VERSION_2,"only reviewed TensorV2 metadata accepted");
    const auto &s=src[i].v2;
    require(s.name && names.insert(s.name).second,"missing/duplicate context tensor name");
    require(s.type==(output?QNN_TENSOR_TYPE_APP_READ:QNN_TENSOR_TYPE_APP_WRITE),"unexpected tensor direction");
    require(s.dataFormat==QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,"non-flat tensor rejected");
    require(s.quantizeParams.encodingDefinition==QNN_DEFINITION_UNDEFINED,"quantized IO not supported by this contract");
    auto &o=owned[i];
    o.bytes=bytes_for(uint32_t(s.dataType),s.rank,s.dimensions);
    o.name=s.name;
    if(s.rank) o.dims.assign(s.dimensions,s.dimensions+s.rank);
    if(s.isDynamicDimensions) for(uint32_t j=0;j<s.rank;++j) require(!s.isDynamicDimensions[j],"dynamic tensor rejected");
    o.tensor=src[i];
    o.tensor.v2.name=o.name.c_str();
    o.tensor.v2.dimensions=o.dims.empty()?nullptr:o.dims.data();
    o.tensor.v2.isDynamicDimensions=nullptr;
    o.tensor.v2.memType=QNN_TENSORMEMTYPE_RAW;
    o.tensor.v2.clientBuf={nullptr,0};
    bool matched=false;
    for(uint32_t j=0;j<expected;++j) if(same_spec(specs[j],o)) matched=true;
    require(matched,"context metadata contract mismatch for "+o.name);
    flat[i]=o.tensor;
  }
}
bool finite_buffer(const Q8bQnnBuffer &b) {
  const unsigned char *p=static_cast<const unsigned char*>(b.data);
  if(b.spec.dtype==QNN_DATATYPE_FLOAT_16) {
    for(uint64_t i=0;i<b.bytes;i+=2) { uint16_t v; std::memcpy(&v,p+i,2); if((v&0x7c00)==0x7c00) return false; }
  } else if(b.spec.dtype==QNN_DATATYPE_FLOAT_32) {
    for(uint64_t i=0;i<b.bytes;i+=4) { float v; std::memcpy(&v,p+i,4); if(!std::isfinite(v)) return false; }
  }
  return true;
}
void bind(const Q8bQnnBuffer *buffers,uint32_t count,const std::vector<OwnedTensor> &owned,
          std::vector<Qnn_Tensor_t> &tensors,bool output) {
  require(buffers && count==owned.size(),"execute tensor count mismatch");
  std::set<std::string> names;
  for(uint32_t j=0;j<count;++j) {
    require(buffers[j].spec.name && names.insert(buffers[j].spec.name).second,"duplicate execute tensor name");
    require(buffers[j].spec.rank<=8,"execute rank exceeds ABI");
  }
  for(size_t i=0;i<owned.size();++i) {
    const Q8bQnnBuffer *b=nullptr;
    for(uint32_t j=0;j<count;++j) if(same_spec(buffers[j].spec,owned[i])) b=&buffers[j];
    require(b && b->data && b->bytes==owned[i].bytes,"execute buffer spec/length mismatch for "+owned[i].name);
    require(b->bytes<=std::numeric_limits<uint32_t>::max(),"RAW buffer exceeds QNN client size");
    if(!output) require(finite_buffer(*b),"nonfinite input "+owned[i].name);
    else if(b->spec.dtype==QNN_DATATYPE_FLOAT_16 || b->spec.dtype==QNN_DATATYPE_FLOAT_32) std::memset(b->data,0xff,size_t(b->bytes));
    tensors[i].v2.clientBuf={b->data,uint32_t(b->bytes)};
  }
}
}

extern "C" uint32_t q8b_qnn_abi_version(void) { return 1; }
extern "C" void *q8b_qnn_runtime_create(const char *dir,char *error,uint32_t n) {
  error_text(error,n,"");
  if(initialization_attempted.exchange(true)) { error_text(error,n,"QNN initialization already attempted in this process; GPU fallback required"); return nullptr; }
  try {
    require(dir && *dir,"library directory required");
    auto r=std::make_unique<Runtime>();
    r->backend_lib=dlopen((std::string(dir)+"/libQnnHtp.so").c_str(),RTLD_NOW|RTLD_LOCAL);
    if(!r->backend_lib) { const char *msg=dlerror(); throw std::runtime_error(std::string("dlopen HTP: ")+(msg?msg:"failed")); }
    r->system_lib=dlopen((std::string(dir)+"/libQnnSystem.so").c_str(),RTLD_NOW|RTLD_LOCAL);
    require(r->system_lib,"dlopen QnnSystem failed");
    auto get=reinterpret_cast<decltype(&QnnInterface_getProviders)>(dlsym(r->backend_lib,"QnnInterface_getProviders"));
    auto get_system=reinterpret_cast<decltype(&QnnSystemInterface_getProviders)>(dlsym(r->system_lib,"QnnSystemInterface_getProviders"));
    require(get && get_system,"QNN interface provider symbols absent");
    const QnnInterface_t **providers=nullptr; uint32_t count=0;
    check(get(&providers,&count),"getProviders");
    bool found=false;
    for(uint32_t i=0;i<count;++i) if(providers[i] && providers[i]->apiVersion.coreApiVersion.major==QNN_API_VERSION_MAJOR && providers[i]->apiVersion.coreApiVersion.minor==QNN_API_VERSION_MINOR) {r->api=providers[i]->QNN_INTERFACE_VER_NAME;found=true;break;}
    require(found,"core API version does not match reviewed headers");
    const QnnSystemInterface_t **systems=nullptr; count=0;
    check(get_system(&systems,&count),"getSystemProviders"); found=false;
    for(uint32_t i=0;i<count;++i) if(systems[i] && systems[i]->systemApiVersion.major==QNN_SYSTEM_API_VERSION_MAJOR && systems[i]->systemApiVersion.minor==QNN_SYSTEM_API_VERSION_MINOR) {r->sys=systems[i]->QNN_SYSTEM_INTERFACE_VER_NAME;found=true;break;}
    require(found,"system API version does not match reviewed headers");
    require(r->api.logCreate && r->api.backendCreate && r->api.backendFree && r->api.deviceCreate && r->api.deviceFree && r->api.contextCreateFromBinary && r->api.contextFree && r->api.graphRetrieve && r->api.graphExecute && r->sys.systemContextCreate && r->sys.systemContextGetBinaryInfo && r->sys.systemContextFree,"required QNN interface function missing");
    check(r->api.logCreate(log_callback,QNN_LOG_LEVEL_WARN,&r->logger),"logCreate");
    check(r->api.backendCreate(r->logger,nullptr,&r->backend),"backendCreate");
    check(r->api.deviceCreate(r->logger,nullptr,&r->device),"deviceCreate");
    return r.release();
  } catch(const std::exception &e) { error_text(error,n,e.what()); return nullptr; }
  catch(...) { error_text(error,n,"unknown QNN initialization failure"); return nullptr; }
}
extern "C" void *q8b_qnn_graph_load(void *runtime,const char *file,const char *name,
 const Q8bQnnSpec *inputs,uint32_t ni,const Q8bQnnSpec *outputs,uint32_t no,char *error,uint32_t n) {
  error_text(error,n,""); auto *r=static_cast<Runtime*>(runtime);
  if(!r) {error_text(error,n,"null runtime");return nullptr;}
  std::lock_guard<std::mutex> guard(r->lock);
  try {
    require(!r->failed,"QNN runtime disabled after prior failure");
    require(file && name && *name,"context file and exact graph name required");
    auto g=std::make_unique<Graph>(r);
    std::ifstream f(file,std::ios::binary|std::ios::ate);
    require(bool(f),"cannot read context file"); auto len=f.tellg();
    require(len>0 && len<=std::streamoff(512*1024*1024),"invalid context file length");
    g->binary.resize(size_t(len)); f.seekg(0); f.read(reinterpret_cast<char*>(g->binary.data()),len);
    require(bool(f),"short context file read");
    check(r->sys.systemContextCreate(&g->metadata),"systemContextCreate");
    const QnnSystemContext_BinaryInfo_t *info=nullptr; Qnn_ContextBinarySize_t info_size=0;
    check(r->sys.systemContextGetBinaryInfo(g->metadata,g->binary.data(),g->binary.size(),&info,&info_size),"systemContextGetBinaryInfo");
    require(info && info->version==QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3,"unreviewed context metadata version");
    const auto &bi=info->contextBinaryInfoV3;
    require(bi.numGraphs==1 && bi.graphs,"exactly one graph per context required");
    require(bi.graphs[0].version==QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3,"unreviewed graph metadata version");
    const auto &gi=bi.graphs[0].graphInfoV3;
    require(gi.graphName && std::string(gi.graphName)==name,"context graph name mismatch");
    copy_tensors(gi.graphInputs,gi.numGraphInputs,inputs,ni,false,g->input_owned,g->inputs);
    copy_tensors(gi.graphOutputs,gi.numGraphOutputs,outputs,no,true,g->output_owned,g->outputs);
    // Metadata names/dimensions are owned by this Graph; system metadata and binary also remain live.
    check(r->api.contextCreateFromBinary(r->backend,r->device,nullptr,g->binary.data(),g->binary.size(),&g->context,nullptr),"contextCreateFromBinary");
    check(r->api.graphRetrieve(g->context,name,&g->graph),"graphRetrieve");
    ++r->graphs;g->counted=true;
    return g.release();
  } catch(const std::exception &e) {r->failed=true;error_text(error,n,e.what());return nullptr;}
  catch(...) {r->failed=true;error_text(error,n,"unknown graph load failure");return nullptr;}
}
extern "C" int q8b_qnn_execute(void *graph,const Q8bQnnBuffer *inputs,uint32_t ni,
 Q8bQnnBuffer *outputs,uint32_t no,uint64_t *ns,char *error,uint32_t n) {
  error_text(error,n,"");if(ns) *ns=0;auto *g=static_cast<Graph*>(graph);
  if(!g) {error_text(error,n,"null graph");return -1;}
  auto *r=g->runtime;std::lock_guard<std::mutex> guard(r->lock);
  try {
    require(!r->failed && g->graph,"QNN disabled; caller must use GPU for this and subsequent frames");
    bind(inputs,ni,g->input_owned,g->inputs,false);
    bind(outputs,no,g->output_owned,g->outputs,true);
    const auto start=std::chrono::steady_clock::now();
    const auto code=r->api.graphExecute(g->graph,g->inputs.data(),uint32_t(g->inputs.size()),g->outputs.data(),uint32_t(g->outputs.size()),nullptr,nullptr);
    const auto stop=std::chrono::steady_clock::now();
    if(ns) *ns=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count());
    check(code,"graphExecute");
    for(uint32_t i=0;i<no;++i) require(finite_buffer(outputs[i]),std::string("nonfinite/partially written output ")+outputs[i].spec.name);
    for(auto &t:g->inputs) t.v2.clientBuf={nullptr,0};
    for(auto &t:g->outputs) t.v2.clientBuf={nullptr,0};
    return 0;
  } catch(const std::exception &e) {r->failed=true;error_text(error,n,e.what());return -1;}
  catch(...) {r->failed=true;error_text(error,n,"unknown graph execute failure");return -1;}
}
extern "C" int q8b_qnn_graph_free(void *graph,char *error,uint32_t n) {
  error_text(error,n,"");auto *g=static_cast<Graph*>(graph);if(!g)return 0;
  auto *r=g->runtime;std::lock_guard<std::mutex> guard(r->lock);
  auto code=g->release();delete g;
  if(code) {r->failed=true;error_text(error,n,"contextFree QNN error "+std::to_string(code));return -1;}
  return 0;
}
extern "C" int q8b_qnn_runtime_free(void *runtime,char *error,uint32_t n) {
  error_text(error,n,"");auto *r=static_cast<Runtime*>(runtime);if(!r)return 0;
  {std::lock_guard<std::mutex> guard(r->lock);if(r->graphs) {error_text(error,n,"close graphs before runtime");return -1;}}
  delete r;return 0;
}
