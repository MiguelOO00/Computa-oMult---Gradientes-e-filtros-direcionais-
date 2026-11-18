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


    int limiar = 100; //Este parametro é configuravel, acima deste valor o pixel já é considerado uma aresta;



//1 <---------------------------------------- Versão com o OpenCv -------------------------------------------------->

    Mat Imagem = imread("Lena.png", IMREAD_COLOR); 

    //Se nao for encontrada Imagem, o Mat fica vazio;
    if(Imagem.empty()){

        printf("Erro na leitura da imagem.\n");
        return 1;

    }

    //Convertemos a Imagem para Cinzento, o sobel só necessita da intesidade de cada pixel;
    Mat Cinz;
    cvtColor(Imagem, Cinz, COLOR_BGR2GRAY); 

    //Calculamos as nossa derivadas utilizando o Sobel, Escohemos o CV_32F de (Float), devido ao resultado poder dar negativo;
    Mat Gx, Gy;
    Sobel(Cinz, Gx, CV_32F, 1, 0); //Contornos Verticais;
    Sobel(Cinz, Gy, CV_32F, 0, 1); //Contronos Horizontais;

    //Calculamos a Magnitudo do Gradiente, isto vai guardar a força da aresta em cada pixel;
    Mat Mag;
    Mag.create(Cinz.size(), CV_32F); 


    //Percorremos a Imagem e depois e englobamos o Gx e o Gy, no caso de cada pixel, numa só medida;
    for(int Y = 0; Y<Cinz.rows; Y++){ 
        for(int X = 0; X<Cinz.cols; X++){

            float Dx = Gx.at<float>(Y, X); //Variação Horizontal;
            float Dy = Gy.at<float>(Y, X); //Variação Vertical;

            Mag.at<float>(Y, X) = sqrt(Dx * Dx + Dy * Dy); //Quanto maior for a magnitudo, mais forte vai ser a aresta;

        }
    }


    //Normalizamos a Mag para 0..255 para conseguirmos depois, visualizar em 8 Bits;
    Mat gXViz, gYViz, magViz;

    normalize(Gx, gXViz, 0, 255, NORM_MINMAX);
    normalize(Gy, gYViz, 0, 255, NORM_MINMAX);
    normalize(Mag, magViz, 0, 255, NORM_MINMAX);

    //Aqui é que converte para os 8 Bits;
    gXViz.convertTo(gXViz, CV_8U);
    gYViz.convertTo(gYViz, CV_8U);
    magViz.convertTo(magViz, CV_8U);

    imwrite("sobel_opencv_x.png", gXViz);
    imwrite("sobel_opencv_y.png", gYViz);
    imwrite("sobel_opencv_magnitude.png", magViz);

    //Por Fim mostramos os Resultados;
    imshow("Imagem Original", Imagem);
    imshow("Tons de Cinzento", Cinz);
    imshow("Sobel de X", gXViz);
    imshow("Sobel de Y",gYViz);
    imshow("Magnitudo do Gradiente", magViz);


    waitKey(0);             
    destroyAllWindows();    


//2 <---------------------------------------- Versão sem o OpenCv -------------------------------------------------->

    //Agora só utilizamos o OpenCv para ler a Imagem;
    Mat ImgCz = imread("lena.png", IMREAD_GRAYSCALE); 

    if(ImgCz.empty()){

        printf("Erro na leitura da imagem.\n");
        return 1;

    }

    int Alt = ImgCz.rows; //N de linhas;
    int Larg = ImgCz.cols; //N de Colunas;

    //Criamos uma Matriz para guardar o Resultardo Final, esta esta iniciada a 0;
    Mat Magnitude = Mat::zeros(Alt, Larg, CV_8UC1);


    //Criamos o Kernel De X, isto é, os negativos ficam a esquerda e os positivos a direita, o que detecta os contornos veritcais; 
    int SobelX[3][3] = {
        {-1, 0, 1},
        {-2, 0, 2},
        {-1, 0, 1}
    };

    //Criamos o Kernel de Y, isto é, os negativos ficam por cima e os positivos por baixo, o que detecta os contornos horizontais;
    int SobelY[3][3] ={
        {-1,-2,-1},
        { 0, 0, 0},
        { 1, 2, 1}
    };

    //Percorremos a Img pixel por pixel, mas este ignora as bordas de 1 pixel, devido a falta de "Vizinhos";
    for (int Y = 1; Y < Alt - 1; ++Y){
        for(int X = 1; X < Larg -1; ++X){

                float ValX = 0.0f; //Soma do KernelX neste pixel;
                float ValY = 0.0f; //Soma do KernelY neste pixel;


                //Percorre os Vizinhos 3x3 , sendo eles 9;
                for(int KY = -1; KY <= 1; KY++){
                    for(int KX = -1; KX <= 1; KX++){

                        //Acedemos ao pixel vizinho manualmente, na Img original;
                        unsigned char Pixel = ImgCz.at<unsigned char>(Y + KY, X + KX);

                        //Multiplicamos o Vizinho pelo Valor do Kernel e depois ainda o somamos;
                        ValX += Pixel * SobelX[KY + 1][KX + 1];
                        ValY += Pixel * SobelY[KY + 1][KX + 1];

                    }
                }

                //Calculamos a Mag do gradiente, faz uma raiz(Gx^2 +Gy^2), e junta essas duas direçoes numa só medida;
                float Valor = sqrtf(ValX * ValX + ValY * ValY);

                //Aqui vamos normalizar e vamos ainda garantir que o valor está no intervalos de [0, 255];
                if(Valor > 255.0f) Valor = 255.0f; 
                if(Valor < 0.0f) Valor = 0.0f;

                //Por fim Grava o resultado no pixel correpondente da Img Final;
                Magnitude.at<unsigned char>(Y , X) = static_cast<unsigned char>(Valor);

    }
}

    imwrite("sobel_manual_magnitude.png", Magnitude);


    //Por Fim utilizamos o OpenCv Apenas para visualizarmos o Resultado Final;
    namedWindow("Imagem Originaal", WINDOW_AUTOSIZE);
    imshow("Imagem Originaal",ImgCz);

    namedWindow("Filtro de Sobel (Manual C++)", WINDOW_AUTOSIZE);
    imshow("Filtro de Sobel (Manual C++)", Magnitude);

    waitKey(0);
    return 0;
}