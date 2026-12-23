CXX := clang++
CACHE := $(HOME)/Library/Caches/chippytea-tokenizer/lab
.PHONY: all
all:
	$(MAKE) -C ../lab
PYTHON ?= python3
INCLUDE := $(shell $(PYTHON) -c "import sysconfig;print(sysconfig.get_path('include'))")
SUFFIX := $(shell $(PYTHON) -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
ifeq ($(shell uname),Darwin)
PYFLAGS := -undefined dynamic_lookup
endif
.PHONY: native
all: native
native:
	@mkdir -p "$(CACHE)"
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Werror -pthread -fPIC -shared -I"$(INCLUDE)" $(PYFLAGS) native.cpp -o "$(CACHE)/new$(SUFFIX)"
	mv "$(CACHE)/new$(SUFFIX)" "$(CACHE)/_ctfast$(SUFFIX)"
