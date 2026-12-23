#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "speed.cpp"

// Read input storage while the owning tuple and Unicode objects are pinned.
// No Python calls on worker threads.
namespace {
constexpr auto Tag = "chippytea.ct02";
constexpr size_t Limit = 64u << 20;
struct Doc {
    const Byte *data;
    int size;
    int start;
    int count;
};

struct Task {
    Fast *table;
    Doc *docs;
    Id *out, *tmp;
    int n, mode;
    std::atomic<int> cursor{0};
    void run(){
        for(;;){
            int index=cursor.fetch_add(1,std::memory_order_relaxed);
            if(index>=n) return;
            Doc &d=docs[index];
            auto *target=out+d.start, *buf=tmp+d.start;
            if(mode==0) d.count=ct_pairs(table,d.data,d.size,target,buf);
            else {
                int count=mode==1 ? table->tokenize(d.data,d.size,buf)
                                  : mode==2 ? table->scan(d.data,d.size,buf) : table->direct(d.data,d.size,buf);
                d.count=fused(buf,count,target);
            }
        }
    }
    bool parallel(int workers){
        if(workers==1) {run();return true;}
#ifdef __APPLE__
        dispatch_apply_f(workers,DISPATCH_APPLY_AUTO,this,[](void *p,size_t){static_cast<Task*>(p)->run();});
#else
        std::vector<std::thread> pool;
        try { for(int i=1;i<workers;i++)pool.emplace_back([this]{run();}); }
        catch(...){ for(auto &thread:pool)thread.join(); return false; }
        run();
        for(auto &thread:pool)thread.join();
#endif
        return true;
    }
};

void destroy(PyObject *capsule){
    delete static_cast<Fast*>(PyCapsule_GetPointer(capsule,Tag));
}
PyObject *load(PyObject *,PyObject *arg){
    if(!PyBytes_Check(arg) || PyBytes_GET_SIZE(arg)!=446580)
        return PyErr_Format(PyExc_ValueError,"invalid vocabulary");
    auto table=fast_new(reinterpret_cast<const Byte*>(PyBytes_AS_STRING(arg)),int(PyBytes_GET_SIZE(arg)));
    if(!table) return PyErr_Format(PyExc_ValueError,"bad trie");
    auto obj=PyCapsule_New(table,Tag,destroy);
    if(!obj) delete table;
    return obj;
}
PyObject *encode(PyObject *,PyObject *args){
    PyObject *cap,*texts,*ints;
    int mode, workers, packed;
    if(!PyArg_ParseTuple(args,"OO!O!iii",&cap,&PyTuple_Type,&texts,&PyTuple_Type,&ints,&mode,&workers,&packed))
        return nullptr;
    auto table=static_cast<Fast*>(PyCapsule_GetPointer(cap,Tag));
    if(!table)return nullptr;
    auto n=PyTuple_GET_SIZE(texts);
    if(mode<0 || mode>3 || workers<1 || workers>32 || n>65536 || PyTuple_GET_SIZE(ints)!=56320)
        return PyErr_Format(PyExc_ValueError,"invalid batch or encoder option");
    try {
        std::vector<Doc> docs(n);
        size_t total=0;
        for(int i=0;i<n;i++){
            Py_ssize_t size;
            const char *s=PyUnicode_AsUTF8AndSize(PyTuple_GET_ITEM(texts,i),&size);
            if(!s)return nullptr;
            if(size<0 || size_t(size)>Limit-total)return PyErr_Format(PyExc_ValueError,"batch exceeds 64 MiB");
            docs[i]={reinterpret_cast<const Byte*>(s),int(size),int(total),0};
            total+=size;
        }
        std::unique_ptr<Id[]> workspace(new Id[2*total+2]);
        Task task{table,docs.data(),workspace.get(),workspace.get()+total+1,int(n),mode};
        bool ok=true;
        if(total<8192) task.run();
        else {
            Py_BEGIN_ALLOW_THREADS
            ok=task.parallel(std::min<int>(workers,n));
            Py_END_ALLOW_THREADS
        }
        if(!ok)return PyErr_Format(PyExc_RuntimeError,"worker creation failed");
        PyObject *batch=PyList_New(n);
        if(!batch)return nullptr;
        for(int i=0;i<n;i++){
            Doc d=docs[i];
            const auto *ids=workspace.get()+d.start;
            PyObject *row=packed ? PyBytes_FromStringAndSize(reinterpret_cast<const char*>(ids),2*d.count)
                                 : PyList_New(d.count);
            if(!row){Py_DECREF(batch);return nullptr;}
            if(!packed)for(int j=0;j<d.count;j++)
                PyList_SET_ITEM(row,j,Py_NewRef(PyTuple_GET_ITEM(ints,ids[j])));
            PyList_SET_ITEM(batch,i,row);
        }
        return batch;
    } catch(const std::bad_alloc &){return PyErr_NoMemory();}
}
PyMethodDef methods[]={{"load",load,METH_O,nullptr},{"encode",encode,METH_VARARGS,nullptr},{nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_ctfast",nullptr,-1,methods,nullptr,nullptr,nullptr,nullptr};
}
PyMODINIT_FUNC PyInit__ctfast(){return PyModule_Create(&module);}
