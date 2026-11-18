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

    //Lemos a Img a cores;
    Mat Img = imread("Lena.png", IMREAD_COLOR);


    if(Img.empty()){

        printf("Erro na leitura da imagem.\n");
        return 1;

    }

    //Convertemos para tons de Cinz, o nosso laplaciano só necessita apenas da intensidade de cada pixel;
    Mat Cinz;
    cvtColor(Img, Cinz, COLOR_BGR2GRAY);

    //Suavizamos com um Filtro Gaussiano 3 x 3, este reduz o ruido da Img, que o proprio Laplaciano iria devolver;
    Mat Sv;
    GaussianBlur(Cinz, Sv, Size(3, 3), 0);

    //Aplicamos o nosso Laplaciano a Img já suavizada, o CV_32F (Float) devido ao resultado poder devolver negativo;
    Mat Lap;
    Laplacian(Sv, Lap, CV_32F, 3);


    //Normalizamos para 0..255 para conseguirmos depois, visualizar em 8 Bits;
    Mat LapVis;
    normalize(Lap, LapVis, 0, 255, NORM_MINMAX);
    LapVis.convertTo(LapVis, CV_8U);

    //Guardamos os Resultados do OpenCv, no caso um Png da Imagem já com o filtro;
    imwrite("log_opencv_suave.png", Sv);
    imwrite("log_opencv_laplaciano.png", LapVis);
    
    //Visualizamos os Resultados da Versoa com OpenCv;
    imshow("Imagem Original", Img);
    imshow("Tons de Cinzento", Cinz);
    imshow("Suavizada com (Gaussiano)", Sv);
    imshow("Laplaciano do Gaussiano", LapVis);

    waitKey(0);             
    destroyAllWindows();    


//2 <---------------------------------------- Versão sem o OpenCv -------------------------------------------------->

    //Apenas utilizamos o OpenCv para Visualizar a Img;
    Mat ImgCz = imread("Lena.png", IMREAD_GRAYSCALE);

    if(ImgCz.empty()){

        printf("Erro na leitura da imagem.\n");
        return 1;

    }

    int Alt = ImgCz.rows;     //N de linhas da Img;
    int Larg = ImgCz.cols;    //N de Colunas da Img;

    //Criamos duas Img inicializadas a 0, no caso preto;
    Mat SvManual = Mat::zeros(Alt, Larg, CV_8UC1);
    Mat LapManual = Mat::zeros(Alt, Larg, CV_8UC1);

    //Criamos uma Mascara de suavizaçao poderada, onde o centro vai pesar mais;
    int Gauss[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    //Criamos uma Mascara de laplace, onde o centro é positivo e os vizinhos são negativos;
    int Laplace[3][3] = {
        { 0, -1,  0},
        {-1,  4, -1},
        { 0, -1,  0}
    };

    //Suavisamos a Img com a mascara de Gauss, ignorando a borda de 1 Pixel;
    for(int Y = 1; Y < Alt - 1; Y++){
        for(int X = 1; X < Larg - 1; X++){

            float Sm = 0.0f;   //A Soma da máscara, fica neste Pixel;

            //Este percorre os 9 vizinhos e multiplica cada um pelo pesa da mascara;
            for(int KY = -1; KY <= 1; KY++){
                for(int KX = -1; KX <= 1; KX++){

                    unsigned char Pxl = ImgCz.at<unsigned char>(Y + KY, X + KX);
                    Sm += Pxl * Gauss[KY + 1][KX + 1];

                }
            }

            float Vl = Sm / 16.0f;

            SvManual.at<unsigned char>(Y, X) = static_cast<unsigned char>(Vl);
        }
    }


    //Aplicamos já o Laplace a Img já suavizada, onde este já começa a 2 devido a borda da suavização ter ficado a 0;
    for(int Y = 2; Y < Alt - 2; Y++){
        for(int X = 2; X < Larg - 2; X++){

            float Sm = 0.0f;   

            
            for(int KY = -1; KY <= 1; KY++){
                for(int KX = -1; KX <= 1; KX++){

                    unsigned char Pxl = SvManual.at<unsigned char>(Y + KY, X + KX);
                    Sm += Pxl * Laplace[KY + 1][KX + 1];

                }
            }

            float Vl = fabs(Sm);   //ValorAbsuluto;

            
            if(Vl > 255.0f) Vl = 255.0f;
            if(Vl < 0.0f) Vl = 0.0f;

            LapManual.at<unsigned char>(Y, X) = static_cast<unsigned char>(Vl);
        }
    }

    imwrite("log_manual_suave.png", SvManual);
    imwrite("log_manual_laplaciano.png", LapManual);

    namedWindow("Imagem Original", WINDOW_AUTOSIZE);
    imshow("Imagem Original", ImgCz);

    namedWindow("Suavizada (Manual C++)", WINDOW_AUTOSIZE);
    imshow("Suavizada (Manual C++)", SvManual);

    namedWindow("Laplaciano do Gaussiano (Manual C++)", WINDOW_AUTOSIZE);
    imshow("Laplaciano do Gaussiano (Manual C++)", LapManual);

    waitKey(0);   
    return 0;

}