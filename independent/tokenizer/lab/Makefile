CXX := clang++
CACHE := $(HOME)/Library/Caches/chippytea-tokenizer/lab
.PHONY: all
all:
	@shasum -a 256 -c frozen.sha256
	@mkdir -p "$(CACHE)"
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -shared pairs.cpp -o "$(CACHE)/codec.new.dylib"
	mv "$(CACHE)/codec.new.dylib" "$(CACHE)/codec.dylib"
