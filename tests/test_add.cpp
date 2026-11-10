#include "add.hpp"
#include <iostream>

int main(){
    const int actual = add(2,3);
    const int expected = 5;
    if(actual != expected){
        std::cerr << "add(2,3): expected "
            << expected <<", got "<<actual<<std::endl;
        return 1;
    }
    return 0;
}
