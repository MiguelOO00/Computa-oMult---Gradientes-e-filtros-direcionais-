#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <math.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>


using namespace cv;

int main()
{

    int Limiar = 50;   //Parametro configuravel -> acima deste valor o pixel é considerado aresta;

    //Lemos a Imagem ja em tons de cinzento -> o Prewitt so necessita da intensidade, no caso (1 canal, de 0 a 255);
    Mat Cz = imread("Lena.png", IMREAD_GRAYSCALE);

    //Se a nossa Imagem, Lena, nao for encontrada o Mat fica vazio, e depois o programa é encerrado;
    if (Cz.empty()) {
        printf("Erro na leitura.\n");
        return 1;
    }

    int Altura = Cz.rows;    //Numero de linhas da Imagem;
    int Largura = Cz.cols;   //Numero de colunas da Imagem;


    // 1. Versao com o OpenCV ------------------------------------------------------------------------------------
    //O OpenCV nao apresenta uma funcao Prewitt, por isso criamos nos as mascaras;

    //O Px -> Este vai comparar o lado direito com o lado esquerdo nas 3 linhas, deteta as variacoes na horizontal;
    Mat KernelX = (Mat_<float>(3, 3) << -1, 0, 1, -1, 0, 1, -1, 0, 1);

    //O Py -> Este vai comparar a linha de baixo com a linha de cima nas 3 colunas, deteta as variacoes na vertical;
    Mat KernelY = (Mat_<float>(3, 3) << -1, -1, -1, 0, 0, 0, 1, 1, 1);

    Mat Gx, Gy, Mag;
    filter2D(Cz, Gx, CV_32F, KernelX);   //Aplicamos o Px em cada Pixel -> CV_32F (float), porque o resultado pode dar negativo;
    filter2D(Cz, Gy, CV_32F, KernelY);   //Aplicamos o Py em cada Pixel -> o sinal so indica se fica mais claro ou mais escuro;
    magnitude(Gx, Gy, Mag);              //Junta as nossas duas direcoes -> raiz(Gx^2 + Gy^2);

    Mat MagnitudeCV, ArestasCV;

    convertScaleAbs(Mag, MagnitudeCV);                                //Passa de float para 0..255, assim ja a conseguimos visualizar;
    threshold(MagnitudeCV, ArestasCV, Limiar, 255, THRESH_BINARY);    //Acima do nosso limiar fica 255 (branco), o resto fica 0 (preto);

    // 2. Versao manual ------------------------------------------------------------------------------------

    //Criamos as mesmas mascaras mas com int -> desta vez somos nos que calculamos;
    int Px[3][3] = { { -1, 0, 1 }, { -1, 0, 1 }, { -1, 0, 1 } };      //Prewitt X, onde todas as linhas pesam 1;

    int Py[3][3] = { { -1, -1, -1 }, { 0, 0, 0 }, { 1, 1, 1 } };      //Prewitt Y, onde todas as colunas pesam 1;

    //As Imagens comecam todas a 0 -> as bordas que nao foram calculadas ficam a preto;
    Mat MagManual = Mat::zeros(Altura, Largura, CV_8UC1);   //CV_8UC1 -> 1 canal de 8 bits (0 a 255);
    Mat ArestasManual = Mat::zeros(Altura, Largura, CV_8UC1);

    //Comecamos em 1 e acabamos antes da ultima linha/coluna -> assim a janela 3x3 nunca sai da Imagem;
    for (int y = 1; y < Altura - 1; y++) {
        for (int x = 1; x < Largura - 1; x++) {

            float SomaX = 0.0f;   //Resultado da Mascara X neste Pixel;
            float SomaY = 0.0f;   //Resultado da Mascara Y neste Pixel;

            //Este percorre os 9 pixeis vizinhos;
            for (int i = -1; i <= 1; i++) {
                for (int j = -1; j <= 1; j++) {

                    //Multiplicamos cada vizinho pelo peso da mascara e somamos;
                    SomaX += Px[i + 1][j + 1] * Cz.at<uchar>(y + i, x + j);
                    SomaY += Py[i + 1][j + 1] * Cz.at<uchar>(y + i, x + j);

                }
            }

            float Valor = sqrt(SomaX * SomaX + SomaY * SomaY);   //Magnitude -> raiz(Gx^2 + Gy^2), a forca da aresta;
            if (Valor > 255.0f) Valor = 255.0f;                  //Limitamos a 255 -> é o maximo que cabe em 8 bits;
            MagManual.at<uchar>(y, x) = (uchar)Valor;            //Guarda o valor -> (uchar) passa de float para 0..255;

            //O Limiar foi realizado a mao -> se a magnitude passar o limiar, o pixel fica branco;
            if (Valor > Limiar) {
                ArestasManual.at<uchar>(y, x) = 255;
            }
        }
    }

    // 3. Guardar e mostrar --------------------------------------------------------------------------------

    //Guarda os Resultados -> com o algoritmo e a versao no nome;
    imwrite("prewitt_opencv_magnitude.png", MagnitudeCV);
    imwrite("prewitt_opencv_arestas.png", ArestasCV);
    imwrite("prewitt_manual_magnitude.png", MagManual);
    imwrite("prewitt_manual_arestas.png", ArestasManual);

    //Mostra os resultados todos ao mesmo tempo -> para comparar as duas versoes;
    imshow("Original", Cz);
    imshow("OpenCV - Magnitude", MagnitudeCV);
    imshow("OpenCV - Arestas", ArestasCV);
    imshow("Manual - Magnitude", MagManual);
    imshow("Manual - Arestas", ArestasManual);
    waitKey(0);   //Fica a aguardar por uma tecla;

    return 0;
}