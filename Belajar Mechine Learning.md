
*By Chandra Agung Rizky <rizkycchandra@gmail.com>*

Tulisan ini dubuat untuk mendokumentasikan cara saya belajar **Mechine Learning** dari dasar.

> note: saya bukan seorang ahli matimatika atau tech, hanya manusia biasa yang penasaran.

Pada tulisan ini saya menggunakan **cpp** sebagai bahasa pemrograman, kenapa cpp?. karena saya ingin sekali belajar dari dasar dan memahami cara kerja metematika atau proses saat training suatu model atau membuat NLP. Saat belajar hal baru, pondasi ilmu harus kita pelajari dengan sungguh-sungguh, kita analogikan seperti membangun suatu rumah. Jika pondasi rapuh, maka kamu hanya bisa membangun rumah yang sederhana, atau malah kamu hanya bisa membeli tenda. Namun, jika pondasinya kuat, kamu akan bisa membangun rumah tidak hanya 1 lantai namun bisa menjadi apartement.

Catatan ini **cocok untuk kamu yang suka membaca dan haus ilmu yang tinggi**, dan catatan ini **Tidak cocok untuk kamu yang mudah menyerah ingin yang mudah mudah saja**.

<div style="page-break-after: always;"></div>
## Sigma

Mari kita mulai dengan gimana cara membaca **sigma**, ini adalah kebingungan pertama yang saya rasakan saat belajar machine learning. Saat kita belajar mechine learning, maka kita akan sering bertemu dengan rumus sigma $\sum$ . Bagaimana cara membaca sigma??, contoh sigma
$$
\sum_{i=1}^n y_{i} * b
$$
simbol sigma $\sum_{i=1}^n$ dibaca" penjulahan dari `i` sama dengan 1 sampai `i` sama dengan `n`. kita ambil contoh di bawa pemrogaman, sigma adalah `looping`. contoh kita punya data $y = [1, 2, 3]$ dan $b = 2$. kalau di translate ke bahasa pemrogaman adalah:

``` c++
vector<double> y = {1, 2, 3};
double b = 2;
double result 0.0;

for (i = 1; i < y.size(), i++) {
	result += y[i] * b;	
}
```


## Matriks

What is Matrix?, dalam matematika, matriks adalah susunan bilangan atau fungsi yang diatur dalam baris, kolom, dan diapit oleh kurung siku, contoh matrix:
$$
A = \begin{Bmatrix}
1 & 2 & 3 \\
4 & 5 & 6
\end{Bmatrix}
$$
$$
B = \begin{Bmatrix}
7 & 8\\
9 & 10\\
11 & 12
\end{Bmatrix}
$$
Dimana matriks $A$ adalah 2 x 3, dan $B$ adalah 3 x 2.

### Perkalian Matriks

Karena kita sudah tau apa itu matriks, seperti pada umumnya, matiks dimatriks kita juga dapat melakukan operasi aritmatika, pada kali ini kita akan belajar mengenai perkailan matrix $A \cdot B$. Uniknya di matriks, kita dapat mengetahui size dari hasil perkalian sebelum kita menghitung. rumusnya:
* $A$ Berukuran: m x n
* $B$ Berukuran: n x p
* hasilnya, matrix $C$ akan berukuran m x p

dengan rumus diatas, maka kita dapat mengambil keseimpulan bahwa hasil matrix $C$ akan berukuran 2 x 2.

untuk rumus pekalian matrix:
$$
C_{ij} = \sum_{k = 1}^{n} A_{ik} \cdot B_{kj}
$$
dengan rumus, diatas, kita dapat meng-implementasikannya menjadi:
$$
C_{1,1} = (1 \cdot 7) + (2 \cdot 9) + (3 \cdot 11) = 7 + 18 + 33 = 58
$$
$$
C_{1,2} = (1 \cdot 8) + (2 \cdot 10) + (3 \cdot 12) = 8 + 20 + 36 = 64
$$
$$
C_{2,1} = (4 \cdot 7) + (5 \cdot 9) + (6 \cdot 11) = 28 + 45 + 66 = 139
$$
$$
C_{2,2} = (4 \cdot 8) + (5 \cdot 10) + (6 \cdot 12) = 32 + 50 + 72 = 154
$$
Jadi matrix $C$ dengan ukuran 2 x 2 adalah
$$
C = \begin{Bmatrix}
58 & 64 \\
139 & 154
\end{Bmatrix}
$$

contoh code di cpp:

``` c++
#include <iostream>
#include <vector>

using namespace std;

vector<vector<double>> multiplyMatrix(
	const vector<vector<double>>& A,
	const vector<vector<double>>& B

){

	int rowsA = A.size();
	int colsA = A[0].size();
	int rowsB = B.size();
	int colsB = B[0].size();
	
	if (colsA != rowsB) {
		throw runtime_error("Ukuran matriks tidak sesuai untuk perkalian");
	}


	vector<vector<double>> C(rowsA, vector<double>(colsB, 0));
	
	for (int i = 0; i < rowsA; i++) {
		for (int j = 0; j < colsB; j++) {
			for (int k = 0; k < colsA; k++) {
				C[i][j] += A[i][k] * B[k][j];
			}
		}
	}
	
	return C;

}

  

void printMatrix(const vector<vector<double>>& M) {
	for (auto& row : M) {
		for (auto val : row) {
			cout << val << " ";
		}
		cout << endl;
	}
}

  

int main() {

	vector<vector<double>> A = {
		{1, 2, 3},
		{4, 5, 6}
	};

	vector<vector<double>> B = {
		{7, 8},
		{9, 10},
		{11, 12}
	};

  
	auto C = multiplyMatrix(A, B);
	printMatrix(C);

	return 0;

}
```
<div style="page-break-after: always;"></div>
## Gadient Descent & Linear Regression

### Persamaan Linear Regression

Rumus umum prediksi model linear regression:
$$

y = m \cdot x + b

$$

Keterangan:
* 𝑦 → nilai prediksi
* 𝑚 → slope / kemiringan garis. kalau nantinya kita akan menggunakan simbol $w$ atau weight, ini lebih umum di dunia mechine learning
* 𝑥 → input
* 𝑏 → intercept, kalau di mechine learning kita biasa menyebut sebagai bias.

rumus ini nantinya digunakan untuk memprediksi nilai $\hat{y}$ 

#### Rumus Loss Function (Mean Squared Error - MSE)

Rumus ini digunakan untuk mengukur seberapa jauh prediksi dari data asli.
$$
L = \frac{1}{n} \sum_{i=1}^{n} \left( y_i - \hat{y}_i \right)^2
$$
Jika kita lihat, disana ada $\hat{y}$ , itu adalah alias untuk fungsi **persamaan linear regression** diatas. dan kalau kita lihat ada $\frac{1}{n}$ , kenapa muti di kali?, $\frac{1}{n}$ di depan itu hanya membagi total error supaya menjdai mean squared error (MSE), kalau tidak dikali itu menjadi **sum of squared error (SSE)**.

#### Contoh perhitungan
Dataset:
* $x$ = [1,2,3,4]
* $y$ = [2,4,6,8]

di awal kita set $m$ = 1.0, dan $b$ = 0.0. ingat, m ini nantinya akan jadi weight di machine learning, dan b ini bias.

untuk table perhitungannya akan jadi seperti ini

| i   | x   | y   | $\hat{y} = m \cdot x + b$ | $error = (y - \hat{y})$ | $error^2$ |
| --- | --- | --- | ------------------------- | ----------------------- | --------- |
| 1   | 1   | 2   | 1                         | 1                       | 1         |
| 2   | 2   | 4   | 2                         | 2                       | 4         |
| 3   | 3   | 6   | 3                         | 3                       | 9         |
| 4   | 4   | 8   | 4                         | 4                       | 16        |
$$
\sum error^2 = (1 + 4 + 9 + 16) = 30
$$
$$
n = 4 \Rightarrow MSE = \frac{1}{4} \cdot 30 = 7.5
$$

jadi di satu epoch dengan m = 1.0 dan b = 0.0, kita dapat nilai loss 7.5. Mungkin dari kalian akan bertanya, apakah nilai m dan b akan selalu constant?, jawabannya tidak, kita nanti akan mempelajari gimana caranya komputer dapat mengubah m dan b dengan sendirinya, sehingga mendapat data yang lebih baik.

sample code untuk menghitung Loss

``` c++

// rumus linear regression m * x + b
double linearRegression(double m, double x, double b) {
	return m * x + b;
}

// fungsi ini untuk mencari loss
double computeMSE(
	const vector<double>& x, 
	const vector<double>& y, 
	double m, double b){
	
	double totalEerror = 0.0;
	for (int i = 0; i < x.size(); i++) {
		double y_pred = linearRegression(m, x, b)
		// karena rumusnya error^2 maka kita kali pangkatkan
		totalError += (y[i] - y_pred) * (y[i] - y_pred)
	}
	// code dibawah mewakili 1/n * SSE
	return totalError / x.size(); 
}

```

<div style="page-break-after: always;"></div>
### Gradient Descent

Kalau kamu ingat pada tulisan sebelumnya tentang gimana m dan b di ubah, nah ini saatnya kita mempelajari tersebut. 

Apa sih tujuan kita menggunakan **Gradient Descent**, dengan gradient descent, kita dapat mencari arah penurunan tercepat untuk MSE dengan mengubah $m$ dan $b$. Rumusnya:
$$
m ← m - \alpha \cdot \frac{\partial MSE}{\partial m}
$$
$$
b ← b - \alpha \cdot \frac{\partial MSE}{\partial b}
$$
#### Turunan parsial terhadap nilai $m$
$$
\frac{\partial MSE}{\partial m} = \frac{\partial}{\partial m}\big[\frac{1}{n} \sum_{i=1}^n(y_i - (mx_i + b )) ^ 2 \big]
$$
$$
= \frac{1}{n} \sum_{i=1}^n2 \cdot (y_i - (mx_i + b)) \cdot (-x_i)
$$
jika di sederhanakan:
$$
= -\frac{2}{n} \sum_{i=1}^{n}x_i \cdot (y_i - (mx_i + b))
$$
jadi rumus untuk mengupdate nilai $m$ dengan gradient descent adalah:
$$
m ← m - \alpha \cdot -\frac{2}{n} \sum_{i=1}^{n}x_i \cdot (y_i - (mx_i + b))
$$

#### Turunan parsial terhadap nilai $b$
$$
\frac{\partial MSE}{\partial b} = \frac{\partial}{\partial b}\big[\frac{1}{n} \sum_{i=1}^n(y_i - (mx_i + b )) ^ 2 \big]
$$$$
= \frac{1}{n} \sum_{i=1}^n2 \cdot (y_i - (mx_i + b)) \cdot (-1)
$$
jika di sederhanakan
$$
= -\frac{2}{n} \sum_{i=1}^{n}(y_i - (mx_i + b))
$$

jadi rumus untuk mengupdate nilai $b$ dengan gradient descent adalah:
$$
b ← b - \alpha \cdot -\frac{2}{n} \sum_{i=1}^{n}(y_i - (mx_i + b))
$$
contoh implementasi di cpp:

``` c++

void gradientDescent(
	vector<double>& x, 
	vector<double>& y, 
	double& m, 
	double& b, 
	double alpha, 
	int epochs) {
	
	int n = x.size();	
	for (int i = 0; i < epochs; i++) {
		// variable ini dipakai untuk menyimpan data gradient sementara
		double m_gradient = 0.0;
		double b_gradient = 0.0;
		
		// cari nilai turunan
		for (int j = 0; j < n; j++) {
			double y_pred = linearRegression(m, x[j], b);
			// fungsi turunan parsial terhadap m
			m_gradient += -2.0 * x[j] * (y[j] - y_pred);
			// fungsi turunan parsial terhadap b
			b_gradient += -2.0 * (y[j] - y_pred);
		}
		
		m -= (m_gradient / n) * alpha;
		b -= (b_gradient / n) * alpha;
	}
}

```

full code untuk **Gradient descent & linear regression**

``` c++
#include <iostream>
#include <vector>
using namespace std;

double linearRegression(double m, double x, double b) {
	return m * x + b;
}

// fungsi ini untuk mencari loss
double computeMSE(
	const vector<double>& x, 
	const vector<double>& y, 
	double m, double b){
	
	double totalEerror = 0.0;
	for (int i = 0; i < x.size(); i++) {
		double y_pred = linearRegression(m, x, b)
		// karena rumusnya error^2 maka kita kali pangkatkan
		totalError += (y[i] - y_pred) * (y[i] - y_pred)
	}
	// code dibawah mewakili 1/n * SSE
	return totalError / x.size(); 
}

void gradientDescent(
	vector<double>& x, 
	vector<double>& y, 
	double& m, 
	double& b, 
	double alpha, 
	int epochs) {
	
	int n = x.size();	
	for (int i = 0; i < epochs; i++) {
		// variable ini dipakai untuk menyimpan data gradient sementara
		double m_gradient = 0.0;
		double b_gradient = 0.0;
		
		// cari nilai turunan
		for (int j = 0; j < n; j++) {
			double y_pred = linearRegression(m, x[j], b);
			// fungsi turunan parsial terhadap m
			m_gradient += -2.0 * x[j] * (y[j] - y_pred);
			// fungsi turunan parsial terhadap b
			b_gradient += -2.0 * (y[j] - y_pred);
		}
		
		m -= (m_gradient / n) * alpha;
		b -= (b_gradient / n) * alpha;
		
		if (i % 100 == 0) {
		// this code for check MSE with current weight and bias
			cout << "Epoch " << i
			<< " MSE: " << computeMSE(x, y, m, b)
			<< " m: " << m
			<< " b: " << b << endl;
		}
	}
}

int main() {
	vector<double> x = {1, 2, 3, 4, 5};
	vector<double> y = {2, 4, 6, 8, 10};
	
	double m = 0.0; // weight
	double b = 0.0; // bias
	double alpha = 0.01; // learning rate
	int epochs = 1000;
	
	gradientDescent(x, y, m, b, alpha, epochs);
	
	cout << "Hasil akhir: y = " << m << "x + " << b << endl;
	
	return 0;
}
```

<div style="page-break-after: always;"></div>
### Optimasi Gradient Descent

Kita sebelumnya sudah mempelajari gradient descent, langkah selanjutnya kita akan mempelajari cara optimasi gradient descent.

#### 1. Batch Gradient Descent (BGD)

Ini adalah gradient descent yang sudah kita pelajari sebelumnya, dimana kita menggunakan **seluruh data** untuk menghitung turunan (gradient) sebelum update parameter.

Kita kemarin memakai rumus ini:
$$
m ← m - \alpha \cdot \frac{1}{n}\sum_{i=1}^{n} \frac{\partial L}{\partial m_{i}}
$$
$$
b ← b - \alpha \cdot \frac{1}{n}\sum_{i=1}^{n} \frac{\partial L}{\partial b_{i}}
$$

Dengan rumus ini kita memiliki kelebihan dan juga kekurangan
* kelebihan -> stabil, kovergen halus
* kelemahan -> lambat kalau datanya besar, karena kita harus menggunakan **seluruh data** untuk mendapatkan nilai gradient

Legend:
$L$ -> Loss atau MSE
<div style="page-break-after: always;"></div>
#### 2. Stocastic Gradient Descent (SGD)

Kalau cara SGD ini berbanding terbalik dengan BGD tadi, jika BGD menggunakan seluruh data untuk mendapatkan nilai gradient, SGD ini hanya menggunakan **1 data** sebelum mengupdate parameter.

Sehingga rumusnya menjadi seperti ini:

$$
m = m - \alpha \cdot \frac{\partial L}{\partial m_{i}}
$$
$$
b = b - \alpha \cdot \frac{\partial L}{\partial b_{i}}
$$

* Kelebihan: Dengan menggunakan rumus ini jauh lebih cepat untuk data yang besar.
* Kekurangan: Tidak mulus, karena setiap update berdasarkan 1 data saja.

##### Contoh
Dataset:
$$
(x, y) = \{(1,2), (2,4), (3,6)\}
$$
Nilai  awal:
$$
m = 0, b = 0, \alpha = 0.1
$$
**Remus turuan Loss (MSE) untuk SGD**
$$
\frac{\partial L}{\partial m} = -2x_i(y_{i} - (mx_{i} + b))
$$
$$
\frac{\partial L}{\partial b} = -2(y_{i} - (mx_{i} + b))
$$


| i   | x   | y   | $\hat{y} = m \cdot x + b$ | error $y - \hat{y}$ | $m = m - \alpha \cdot \frac{\partial L}{\partial m_{i}}$ | $b = b - \alpha \cdot \frac{\partial L}{\partial b_{i}}$ |
| --- | --- | --- | ------------------------- | ------------------- | -------------------------------------------------------- | -------------------------------------------------------- |
| 1   | 1   | 2   | 0                         | 2                   | 0.4                                                      | 0.4                                                      |
| 2   | 2   | 4   | 1.2                       | 2.8                 | 1.52                                                     | 0.96                                                     |
| 3   | 3   | 6   | 5.52                      | 0.48                | 1.808                                                    | 1.056                                                    |
Dari dataset di atas, dalam 1 epoch kita mendapatkan
$$
m \approx 1.808, b \approx 1.056
$$

##### Contoh Implementasi di Code

untuk fungsi comput MSE kita pakai yang kemarin:
``` c++
double computeMSE(const vector<double>& x, const vector<double>& y, double m, double b) {
	double totalError = 0.0;
	
	for (size_t i = 0; i < x.size(); i++) {
		double y_hat = m * x[i] + b;
		// karena kita dirumus adalah kuadrat maka kita perlu kalikan 2 kali seperti di bawah
		totalError += (y[i] - y_hat) * (y[i] - y_hat);
	}
	// ini adalah code untuk menghitung 1/n
	return totalError / x.size();
}
```

kita hanya mengupdate sedikit code pada gradientDescent
``` c++
void gradientDescent(vector<double>& x, vector<double>& y, double& m, double& b, double alpha, int epochs) {

	int n = x.size();
	for (int i = 0; i < epoch; i++) {
		double m_gradient = 0.0;
		double b_gradient = 0.0;
	
		for (int j = 0; j < n; j++) {
			double pred = m * x[j] + b;
			double error = y[j] - pred;
			
			m_gradient = -2.0 * x[j] * error;
			// fungsi gradien descent terhadap b
			b_gradient = -2.0 * error;
			
			m -= (alpha * m_gradient);
			b -= (alpha * b_gradient);
		}

		if (i % 100 == 0) {
			cout << "Epoch " << i
			<< " MSE: " << computeMSE(x, y, m, b)
			<< " m: " << m
			<< " b: " << b << endl;
		}
	}
}
```

perbedaan terletak bagaimana kita mengupdate nilai m dan b. Kalau kalian ingat, pada **Batch Gradient Descent** kita menampung dulu semua data sebelum kita update $m$ dan $b$

```c++
// code BGD kemarin
for (int i = 0; i < epochs; i++) {
	double m_gradient = 0.0;
	double b_gradient = 0.0;
	
	for (int j = 0; j < n; j++) {
		double y_pred = m * x[j] + b;
		
		m_gradient += -2.0 * x[j] * (y[j] - y_pred);
		b_gradient += -2.0 * (y[j] - y_pred);

	}
	
	m -= (m_gradient / n) * alpha;
	b -= (b_gradient / n) * alpha;
}
```

Jika di SGD kita mengupdate langsung parameter $m$ dan parameter $b$

full code:

```c++
#include <iostream>
#include <vector>

using namespace std;

double computeMSE(const vector<double>& x, const vector<double>& y, double m, double b) {
	double totalError = 0.0;
	
	for (size_t i = 0; i < x.size(); i++) {
		double y_hat = m * x[i] + b;
		// karena kita dirumus adalah kuadrat maka kita perlu kalikan 2 kali seperti di bawah
		totalError += (y[i] - y_hat) * (y[i] - y_hat);
	}
	// ini adalah code untuk menghitung 1/n
	return totalError / x.size();
}

void gradientDescent(vector<double>& x, vector<double>& y, double& m, double& b, double alpha, int epochs) {

	int n = x.size();
	for (int i = 0; i < epoch; i++) {
		double m_gradient = 0.0;
		double b_gradient = 0.0;
	
		for (int j = 0; j < n; j++) {
			double pred = m * x[j] + b;
			double error = y[j] - pred;
			
			m_gradient = -2.0 * x[j] * error;
			// fungsi gradien descent terhadap b
			b_gradient = -2.0 * error;
			
			m -= (alpha * m_gradient);
			b -= (alpha * b_gradient);
		}

		if (i % 100 == 0) {
			cout << "Epoch " << i
			<< " MSE: " << computeMSE(x, y, m, b)
			<< " m: " << m
			<< " b: " << b << endl;
		}
	}
}


int main() {
	vector<double> x = {1, 2, 3, 4, 5};
	vector<double> y = {2, 4, 6, 8, 10};
	
	double m = 0.0; // weight
	double b = 0.0; // bias
	double alpha = 0.01; // learning rate
	
	int epochs = 1000;
	
	gradientDescent(x, y, m, b, alpha, epochs);
	
	cout << "Hasil akhir: y = " << m << "x + " << b << endl;
	return 0;
}
```

<div style="page-break-after: always;"></div>
#### 3. Mini-Batch Gradient Descent (MBGD)

Kalian lihat tadi di BGD kita mendapat kelebihan data lebih baik, namun lebih lambat. di SGD data lebih jelek namun lebih cepat. kalau MBGD ini menggabungkan konsep keduanya. Alih-alih mengambil semua data, di MBGD ini kita hanya **mengambil sekumpulan** (batch) data, sehingga prosesnya jauh lebih cepat dari pada BGD dan lebih bagus dari pada SGD. sehingga MBGD ini berada di tengah tengah BGD dan SGD.

##### Rumus:
misalkan batch berisi index $\beta = \{ i_{1}, i_{2}, \dots, i_{k} \}$ , maka gradientnya:
$$
m = m - \alpha \cdot \frac{1}{k}\sum_{i\in \beta}\frac{\partial L_i}{\partial m}
$$
$$
b = b - \alpha \cdot \frac{1}{k}\sum_{i\in \beta}\frac{\partial L_i}{\partial m}
$$

##### Contoh Code

Untuk code pada MBGD ini mirip dengan BGD, hanya jika BGD kita harus mendapatkan nilai rata rata semua data, kalau MBGD kita hanya perlu mendapatkan nilai rata rata di setiap Batch

``` c++
void gradientDescent(
	vector<double>& x, 
	vector<double>& y, 
	double& m, 
	double& b,
	double alpha, 
	int epochs, 
	int batch_size) {

	int n = x.size();
	
	for (int epoch = 0; epoch < epochs; epoch++) {
		for (int i = 0; i < n; i += batch_size) {
			double m_grad = 0.0;
			double b_grad = 0.0;
			// buat batch size
			int end = min(i + batch_size, n);
			
			
			for (int j = i; j < end; j++) {
				double pred = m * x[j] + b;
				double error = y[j] - pred;
				
				m_grad += -2 * x[j] * error;
				b_grad += -2 * error;
			}
		
			// rata-rata gradien batch
			m_grad /= (end - i);
			b_grad /= (end - i);
			
			// update parameter
			m -= alpha * m_grad;
			b -= alpha * b_grad;
		}
		
		cout << "Epoch " << epoch
		<< " MSE: " << computeMSE(x, y, m, b)
		<< " m: " << m << " b: " << b << endl;
	}
}
```


Kita ambil contoh data x adalah [1,2,3,4], di batch 1 kita memiliki data [1,2] dan batch ke dua kita memiliki data [3,4].

Kalau dari code ini `for (int j = i; j < end; j++)`, disitu kita hanya mengkalkulasi data perbatch, berbeda dengan BGD yang harus mengkalkulasi semua data terlebih dahulu.

full code
```c++
#include <iostream>
#include <vector>

using namespace std;

double computeMSE(const vector<double>& x, const vector<double>& y, double m, double b) {
	double totalError = 0.0;
	
	for (size_t i = 0; i < x.size(); i++) {
		double y_hat = m * x[i] + b;
		// karena kita dirumus adalah kuadrat maka kita perlu kalikan 2 kali seperti di bawah
		totalError += (y[i] - y_hat) * (y[i] - y_hat);
	}
	// ini adalah code untuk menghitung 1/n
	return totalError / x.size();
}

void gradientDescent(
	vector<double>& x, 
	vector<double>& y, 
	double& m, 
	double& b,
	double alpha, 
	int epochs, 
	int batch_size) {

	int n = x.size();
	
	for (int epoch = 0; epoch < epochs; epoch++) {
		for (int i = 0; i < n; i += batch_size) {
			double m_grad = 0.0;
			double b_grad = 0.0;
			// buat batch size
			int end = min(i + batch_size, n);
			
			
			for (int j = i; j < end; j++) {
				double pred = m * x[j] + b;
				double error = y[j] - pred;
				
				m_grad += -2 * x[j] * error;
				b_grad += -2 * error;
			}
		
			// rata-rata gradien batch
			m_grad /= (end - i);
			b_grad /= (end - i);
			
			// update parameter
			m -= alpha * m_grad;
			b -= alpha * b_grad;
		}
		
		cout << "Epoch " << epoch
		<< " MSE: " << computeMSE(x, y, m, b)
		<< " m: " << m << " b: " << b << endl;
	}
}


int main() {
	vector<double> x = {1, 2, 3, 4, 5};
	vector<double> y = {2, 4, 6, 8, 10};
	
	double m = 0.0; // weight
	double b = 0.0; // bias
	double alpha = 0.01; // learning rate
	int batch_size = 3; // batch size
	
	int epochs = 1000;
	
	gradientDescent(x, y, m, b, alpha, epochs, bath_size);
	
	cout << "Hasil akhir: y = " << m << "x + " << b << endl;
	return 0;
}



```

<div style="page-break-after: always;"></div>
## Logistic Regression (Klasifikasi)

Selanjutnya ketika kita sudah tau dan mempelajari **Gradient Descent**, kita akan mempelajari **Logistic Regression**, dengan methode ini, kita dapat membuat simple AI untuk klasifikasi suatu text. Misal ada text `Pakde, aku mau pulsa 10.000 ada kah?` ini termasuk kalimat yang tujuannya beli pulsa atau malak.

### Kenapa Butuh Logistic Regression

* bagus untuk prediksi angka probabilitas

### Rumus Logistic Regression

untuk mencari nilai prediksi atau linear gradient kita memakai rumus yang sama:
$$
z = w \cdot x + b
$$

> analogi kita ganti dari $\hat{y}$ menjadi $z$

Lalu di Logistic Regression, fungsi linear kita perlu bungkus dengan fungsi sigmoid:
$$
\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}
$$
sehingga output $\hat{y}$ selalu 0 dan 1 (probabilitas)

### Fungsi Loss

disini kita tidak bisa memakai fungsi **MSE** lagi untuk menghitung loss, fungsi loss yang dipakai adalah:
$$
L = - \frac{1}{n}\sum_{i = 1}^n (y_{i} \cdot \log(\hat{y_{i}}) + (1 - y_{i}) \cdot \log(1 - \hat{y_{i}}))
$$
* jika $y$ = 1, maka nilai loss akan mendekati 1
* dan sebaliknya jika y = 0, maka nilai loss akan mendekati 0

### Contoh Perhitungan

dataset, $x = [0,1]$ dan $y = [0,1]$.

dan model awal $w = 1$, $b = 0$

maka:

untuk $x=0$
$$
z = (1)(0) + 0 = 0 \Rightarrow \hat{y} = \sigma(0) = 0.5
$$
loss untuk data $y=0$
$$
L = -[0 \cdot log(0.5) + (1 - 0) \cdot log(1 - 0.5)] = -log(0.5) \approx 0.693
$$
untuk $x=1$
$$
z = (1)(1) + 0 = 1 \Rightarrow \hat{y} = \sigma(1) \approx 0.731
$$

untuk $y=1$
$$
L = -[1 \cdot log(0.731) + (1 - 1) \cdot log(1 - 0.731)] = -log(0.731) \approx 0.313
$$

rata-rata loss
$$
\frac{0.639 + 0.313}{2} = 0.503
$$
<div style="page-break-after: always;"></div>
### Contoh Real Case

Kita akan membuat simple AI untuk mengklasifikasi kalimat seperti contoh diatas, apakah suatu kalimat itu bertujuan membeli atau memalak.

kita buat dulu fungsi sigmoidnya dari rumus diatas:
```c++
// Sigmoid function
double sigmoid(double z) {
	return 1.0 / (1.0 + exp(-z));
}
```

Kita akan membuat dataset dan mengategorikan data terlebih dahulu

```c++ 
vector<pair<string,double>> data = {
	{"mau beli pulsa", 1},
	{"mau beli data", 1},
	{"beli data mas", 1},
	{"ada data berapa giga", 1},
	{"bagi kuota dong", 0},
	{"minta kuotanya dong", 0},
	{"minta pulsa dong", 0},
	{"beli pulsa 5 ribu mas", 1},
	{"mau pulsa coy", 0},
	{"ada kuota berapa giga mas", 1}
};
```

`1` mengindikasikan bahwa kalimat tersebut bertujuan membeli, dan `0` bertujuan untuk memalak. pasti ada pertanyaan, *gimana caranya mengolah string ke rumus-rumus rumit diatas, kan tidak ada angka disana?*. Jawabannya kita butuh mengkonfersikan string tersebut ke double. Kalian dapat menambahkan dataset sesuai dengan keinginan kalian, semakin banyak data semakin bagus

Kita perlu membuat set vocabulary terbelih dahulu
```c++
vector<string> vocab = {"pulsa", "beli", "data", "mau", "giga", "kuota","kuotanya", "berapa", "giga", "coy", "mas"};
```

vocab ini juga kita bisa buat otomatis dari dataset yang kita beri.

Lalu kita buat fungsi `preTraining`, dimana fungsi ini akan mengkonversikan string ke double.
```c++
void preTraining(
	vector<pair<string, double>> data,
	vector<string> vocab, 
	vector<vector<double>> &x, 
	vector<double> &y) {

	for (auto &d: data) {
		vector<double> vec(vocab.size(), 0.0);
		stringstream ss(d.first);
		
		string word;
		while (ss >> word)
		{
			for (int i = 0; i < vocab.size(); i++) {
				if (word == vocab[i]) vec[i] += 1.0;
			}
		}
		
		x.push_back(vec);
		y.push_back(d.second);
	}
}
```

kalau kalian tidak familiar dengan c++ kita akan mencoba membedah pelan pelan fungsi tersebut. Kalau kalian sudah expert bisa skip bagian ini. 

`for(auto &d: data)` ini mirip dengan foreach di bahasa lain. 

`vector<double> vec(vocab.size(), 0.0);` ini digunakan untuk menginisiasi vector baru bernama `vec` dengan ukuran sama dengan size `vocab` dan diinisiasikan dengan value `0.0`.

`stringstream ss(d.first);` d.first ini akan mengambil string pada vector data. dan akan di looping per kata dari suatu kalimat.

Jika `word == vocab[i]` maka pada vector `vec` di index yang sama valuenya di tambah 1.

Next, kita buat fungsi untuk nge-training model
``` c++
void trainModel(
	vector<vector<double>> &x,
	vector<double> &y,
	vector<double> &weights,
	double &bias,
	double lr,
	int epochs
) {

	int n = x.size();
	int m = x[0].size();
	
	for (int epoch = 0; epoch < epochs; epoch++) {
		vector<double> gradients(m, 0.0);
		double bias_grad = 0.0;
	
		// hitung gradien
		for (int i = 0; i < n; i++) {
			double z = bias;
			for (int j = 0; j < m; j++) {
				z += x[i][j] * weights[j];
			}
		
			double pred = sigmoid(z);
			double error = y[i] - pred;
		
		  
			// set gradient
			for (int j = 0; j < m; j++) {
				gradients[j] += error * x[i][j];
			}
		
			bias_grad += error;
		}
		
		// update bobot
		for (int j = 0; j < m; j++) {
			weights[j] += lr * gradients[j] / n;
		}
		
		// update bias
		bias += lr * bias_grad / n;
		
		// hitung loss untuk monitor training
		if (epoch % 100 == 0) {
			double loss = 0.0;
			for (int i = 0; i < n; i++) {
				double z = bias;
				for (int j = 0; j < m; j++) {
					z += x[i][j] * weights[j];
				}
				
				double pred = sigmoid(z);
				loss += -(y[i] * log(pred + 1e-9) + (1 - y[i]) * log(1 - pred + 1e-9));
			}
				
			cout << "Epoch " << epoch << " - Loss: " << loss / n << endl;
		}
	}
}
```

Pada fungsi tersebut kalau kalian cermat, ini mirip dengan pembahasan sebelumnya tentang liniar gradient. bedanya, disini weights berupa vector karena weights ini banyaknya akan sama seperti vocabulary yang sudah kita site. Lalu disana ada parameter `lr` lr adalah Learning Rate, kalau di mathematic kita biasanya pakai alpha.

Difungsi itu saya menggunakan BGD, karena datanya kecil, Kalian bisa ubah sendiri menggunakan SGD atau MBDG. 

Mari kita bahas satu persatu
```c++
double z = bias;
for (int j = 0; j < m; j++) {
	z += x[i][j] * weights[j];
}
```

code block itu adalah implementasi dari rumus **linear gradient**. namun untuk mendapatkan nilai prediksi, kita harus memasukkan ke fungsi sigmoid `double pred = sigmoid(z);`

code `double error = y[i] - pred;` ini untuk menghitung error, dengan rumus $y_{i} - \hat{y_{i}}$. 

lalu kita buat temporary variable untuk menampung jumlah gradient dan bias.

```c++
for (int j = 0; j < m; j++) {
	gradients[j] += error * x[i][j];
}

bias_grad += error;
```

Kalau kalian ingat, weights tadi adalah vector. maka temp gradients juga harus di simpan sebagai vector dengan size sama dengan weights. Setelah semua data di hitung dan mendapatkan nilai jumlah gradient dan bias, selanjutnya kita dapat mengubah nilai weight dan bias. 
```c++
for (int j = 0; j < m; j++) {
	weights[j] += lr * gradients[j] / n;
}

// update bias
bias += lr * bias_grad / n;
```

Kalau kalian ingat, rumus untuk mengupdate nilai weight dan bias adalah ini:
$$
m = m - \alpha \cdot \frac{1}{n} \sum_{i=1}^{n} \frac{\partial L}{\partial m_i}
$$
$$
b = b - \alpha \cdot \frac{1}{n}\sum_{i=1}^{n} \frac{\partial L}{\partial b_i}
$$

Dan kalau kalia lihat, pada block code untuk memonitor loss, disana terdapat `1e-9`. Ini digunakan supaya nilai yang di `log()` tidak benar benar `0` atau `log(0)`.

Sip, setelah kita mendapatkan model yang sudah kita training. Selanjutnya kita buat fungsi untuk memprediksi input.

```c++
int predict(vector<double> x, vector<double> weights, double bias) {
	// membuat 
	double z = bias;
	for (int i = 0; i< x.size(); i++) {
		z += x[i] * weights[i];
	}
	
	double pred = sigmoid(z);
	
	return pred >= 0.5 ? 1 : 0;
}
```

Pada fungsi predict hanya mengembalikan 1 dan 0, seperti yang kita design di awal. Jika dilihat di fungsi `predict` kita full hanya mengimplementasikan **Logistic Regression** dengan Weights data yang sudah kita trains sebelumnya.

untuk full codenya seperti ini
```c++
#include <bits/stdc++.h>

using namespace std;


// Sigmoid function
double sigmoid(double z) {
	return 1.0 / (1.0 + exp(-z));
}

void trainModel(
	vector<vector<double>> &x,
	vector<double> &y,
	vector<double> &weights,
	double &bias,
	double lr,
	int epochs
) {

	int n = x.size();
	int m = x[0].size();
	
	for (int epoch = 0; epoch < epochs; epoch++) {
		vector<double> gradients(m, 0.0);
		double bias_grad = 0.0;
	
		// hitung gradien
		for (int i = 0; i < n; i++) {
			double z = bias;
			for (int j = 0; j < m; j++) {
				z += x[i][j] * weights[j];
			}
		
			double pred = sigmoid(z);
			double error = y[i] - pred;
		
		  
			// set gradient
			for (int j = 0; j < m; j++) {
				gradients[j] += error * x[i][j];
			}
		
			bias_grad += error;
		}
		
		// update bobot
		for (int j = 0; j < m; j++) {
			weights[j] += lr * gradients[j] / n;
		}
		
		// update bias
		bias += lr * bias_grad / n;
		
		// hitung loss untuk monitor training
		if (epoch % 100 == 0) {
			double loss = 0.0;
			for (int i = 0; i < n; i++) {
				double z = bias;
				for (int j = 0; j < m; j++) {
					z += x[i][j] * weights[j];
				}
				
				double pred = sigmoid(z);
				loss += -(y[i] * log(pred + 1e-9) + (1 - y[i]) * log(1 - pred + 1e-9));
			}
				
			cout << "Epoch " << epoch << " - Loss: " << loss / n << endl;
		}
	}
}

void preTraining(
	vector<pair<string, double>> data,
	vector<string> vocab, 
	vector<vector<double>> &x, 
	vector<double> &y) {

	for (auto &d: data) {
		vector<double> vec(vocab.size(), 0.0);
		stringstream ss(d.first);
		
		string word;
		while (ss >> word)
		{
			for (int i = 0; i < vocab.size(); i++) {
				if (word == vocab[i]) vec[i] += 1.0;
			}
		}
		
		x.push_back(vec);
		y.push_back(d.second);
	}
}

```c++
int predict(vector<double> x, vector<double> weights, double bias) {
	// membuat 
	double z = bias;
	for (int i = 0; i< x.size(); i++) {
		z += x[i] * weights[i];
	}
	
	double pred = sigmoid(z);
	
	return pred >= 0.5 ? 1 : 0;
}


int main() {

	// Vocabulary sederhana
	vector<string> vocab = {"pulsa", "beli", "data", "mau", "giga", "kuota","kuotanya", "berapa", "giga", "coy", "mas"};
	
	// Data training (string kalimat + label)
	vector<pair<string,double>> data = {
		{"mau beli pulsa", 1},
		{"mau beli data", 1},
		{"beli data mas", 1},
		{"ada data berapa giga", 1},
		{"bagi kuota dong", 0},
		{"minta kuotanya dong", 0},
		{"minta pulsa dong", 0},
		{"beli pulsa 5 ribu mas", 1},
		{"mau pulsa coy", 0},
		{"ada kuota berapa giga mas", 1}
	};
	
	vector<vector<double>> x;
	vector<double> y;
	
	preTraining(data, vocab, x, y);
	
	vector<double> weights(vocab.size(), 0.0);
	
	double bias = 0.0;
	
	trainModel(x, y, weights, bias, 0.1, 1000);
	
	cout<<endl;
	
	vector<string> inputs = {
		"pakde, beli kuota 10 giga",
		"bagi kuotanya dong mas"
	};
	
	for (auto &input: inputs) {
		vector<double> test(vocab.size(), 0.0);
		
		stringstream ss(input);
		string word;
		while (ss >> word) {
			for (int i = 0; i < vocab.size(); i++) {
				if (word == vocab[i]) test[i] += 1.0;
			}
		}
		
		int result = predict(test, weights, bias);
		
		cout << "Kalimat: " << input << " → Prediksi kelas (1 = beli, 0 = malak): " << result << endl;
	}
	
	return 0;
}
```

Sampai sini teman-teman sudah bisa membuat AI sederhana, dan mengerti proses matematika dibaliknya, sehingga dapat memprediksi dan mengklasifikasi suatu kalimat, Good Jobs.

