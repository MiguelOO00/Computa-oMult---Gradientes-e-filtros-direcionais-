#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

using namespace cv;

int main(){


//1 <---------------------------------------- Versão com o OpenCV -------------------------------------------------->


    Mat Img = imread("Lena.png", IMREAD_COLOR);

    if(Img.empty()){

        printf("Erro no carregamento da Img.\n");
        return 1;

    }
    
    //Convertemos a Img para tons de Cinz;
    Mat Cinz;
    cvtColor(Img, Cinz, COLOR_BGR2GRAY);

    //Suavizamos a Img com o Guassiano de 5 x 5, o que isto faz basicamente é retirar o Ruido que iria ser criado nas Arestas Falsas;
    Mat Suav;
    GaussianBlur(Cinz, Suav, Size(5,5), 1.0);

    //Por Fim Aplicamos o Canny, 50 é o limiar de baixo e 100 o de cima;
    Mat Aresta;
    Canny(Suav, Aresta, 50, 150);


    //Guardamos os resultados do OpenCv em Img;
    imwrite("Canny_OpenCv_Suav.png", Suav);
    imwrite("Canny_OpneCv_Aresta.png", Aresta);


    imshow("Imagem Original", Img);
    imshow("Tons de Cizento", Cinz);
    imshow("Suavizada (Gaussiano)", Suav);
    imshow("Contornos de Canny", Aresta);

    waitKey(0);
    destroyAllWindows();


//2 <---------------------------------------- Versão sem o OpenCv -------------------------------------------------->


 return 0;
 

}