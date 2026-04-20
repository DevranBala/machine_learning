#Veri Yükleme Nasıl Yapılır
# Veri işleme dersindeki bazı örnek kodları burada da kullanacağız.

import numpy as np # Matematiksel veriler için kullanılır.
import pandas as pd #Veriler üzerinde işlem yapmak için kullanılır.
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score #R2 yöntemini tekrar tekrar yazmamak için buraya yazdık.

veriler = pd.read_csv(r"C:\Users\DEVRAN\Desktop\ml_veri_setleri\maas_verisi.csv.txt")


print(veriler)

# Veriyi iki gruba ayırdık.
x=veriler.iloc[:,1:2]  # Eğitim Seviyeleri (bağımsız değişken görevi alır.)
y=veriler.iloc[:,2:]   # Maaşlar(bağımlı değişken görevi alır.)

# Numpy dizi(array) oluşturma
X=x.values
Y=y.values
# DataFreme 'i Numpy dizisine dönüştürürler.


#Lineer Regresyon
#Duğrusal Model Oluşturma
from sklearn.linear_model import LinearRegression

lin_reg=LinearRegression() # Burada bir obje oluşturuyoruz.
lin_reg.fit(X,Y) #Model veriye(x ve y 'ye göre) göre eğitilir.


plt.scatter(X,Y,color='red') # Verideki gerçek noktaları gösterir.
plt.plot(x,lin_reg.predict(X), color= 'blue') #Modelin tahminlerini gösterir (Eğitim seviyesine göre tahmin edilen maaşlar).
plt.show()

print("lineer R2 DEĞERİ")
print(r2_score(Y,lin_reg.predict(X)))

###################################################################################################

#Polinomal Regresyon
#Doğrusal Olmayan (nonlinear model) oluşturma
#2.Dereceden Polinom

# Polinom dönüşümü
from sklearn.preprocessing import PolynomialFeatures
pol_reg = PolynomialFeatures(degree=2)  # 2. derece polinom
x_poly = pol_reg.fit_transform(X)  # Eğitim verilerini polinom hale getir

# Modeli eğit
lin_reg2 = LinearRegression()
lin_reg2.fit(x_poly, y)

# Grafikte Polinom Modelinin Tahminlerini Göster

plt.scatter(X, Y, color='red')
plt.plot(X, lin_reg2.predict(pol_reg.transform(X)), color='blue')  # Polinom model tahminleri
plt.show()

# Tahminler
print(lin_reg2.predict(pol_reg.transform([[11]])))  # 11 yıl eğitim tahmini
print(lin_reg2.predict(pol_reg.transform([[6.6]])))  # 6.6 yıl eğitim tahmini

print("Polynomial  R2 DEĞERİ:") 
print(r2_score(Y,lin_reg2.predict(pol_reg.transform(X))))

#Son olarak yukarıda yaptığımız işlemlerle eğer maaşlar gerçekten doğrusal bir şekilde artıyorsa lineer model daha iyidir.
#Ama eğer maaşlar karmaşık bir eğriye sahipse polinom model daha iyi sonuç verecektir.çünkü daha gerçekçi tahminler yapar.

###################################################################################################################################################


#Destek Vektör İle Tahmin (Support Vector Regression(SVR))
#Destek Vektör Regresyonu verileri içine alabilecek ve minimum marjin değerine sahip olucak bir örnek olarak karşımıza çıkacaktır. 
#SVR kullanmamızın sebebi aslında verilerin doğrusal olmayan bir ilişki gösterdiği durumlarda daha doğru tahminler yapmak için.


#Veri ön işleme şablonundan aldığımız veri ölçeklendirme kodu.

from sklearn.preprocessing import StandardScaler

sc1=StandardScaler() #(Verileri standart normal dağılıma (ortalama 0, standart sapma 1) ölçeklendirmek için kullanılır.)
x_olcekli=sc1.fit_transform(X) #X (eğitim seviyesi) değerlerini ölçekler ve yeni bir dizi döndürür.(x_olcekli)
sc2=StandardScaler()
y_olcekli=np.ravel(sc2.fit_transform(Y.reshape(-1,1))) #Y (maaş) değerlerini ölçekler ve yeni bir dizi döndürür.(y_olcekli)


from sklearn.svm import SVR

svr_reg=SVR(kernel='rbf') # RBF çekirdeği ile SVR modelini oluşturur.
svr_reg.fit(x_olcekli,y_olcekli) # Modeli eğitim verileir ile eğitir.


plt.scatter(x_olcekli,y_olcekli,color='red')
plt.plot(x_olcekli,svr_reg.predict(x_olcekli),color='blue')

plt.show()
print(svr_reg.predict([[11]]))
print(svr_reg.predict([[6.6]]))

print(" SVR  R2 DEĞERİ:") 
print(r2_score(y_olcekli,svr_reg.predict(x_olcekli)))



####################################################################################################################################################
#Karar Ağaçları(Decision Tree) Regresyonu

from sklearn.tree import DecisionTreeRegressor

r_dt=DecisionTreeRegressor(random_state=0)
r_dt.fit(X,Y)
Z=X + 0.5
K=X - 0.4


plt.scatter(X,Y,color='red')
plt.plot(x,r_dt.predict(X),color='blue')

plt.plot(x,r_dt.predict(Z),color='green')
plt.plot(x,r_dt.predict(K),color='yellow')    

plt.show()
print(r_dt.predict([[11]]))
print(r_dt.predict([[6.6]]))


print("Decision Tree R2 DEĞERİ:") 
print(r2_score(Y,r_dt.predict(X)))

#Burada R2 değeri tam olarak mükemmel olan 1 çıkmasının nedeni noktaların tam olarak aynı hizada grafik üzerinde olmasından kaynaklanır.

###################################################################################################################################################

#Rassal Ağaçları(Random Forest) Regresyonu

#Rassal ağaçları birden fazla karar ağacından oluşur. 
#Random Forest, çok sayıda bağımsız karar ağacını oluşturur ve her birini farklı veri alt kümesi ile eğitir.
#Daha büyük veri setlerinde, genelleme ve güvenilirlik istediğinde kullanılır.
#Özellikle veri karmaşık olduğunda, karar ağacının tek başına güçlü olmadığı yerlerde daha iyi sonuçlar verir.
#Kollektif öğrenme(Ensemble Learning) kavramı burada çok baskındır, birden fazla öğrenme modelinin bir arada çalışarak tek bir modelin yapabileceğinden daha güçlü bir tahmin yapmasını sağlayan bir yöntemdir.


from sklearn.ensemble import RandomForestRegressor

rf_reg=RandomForestRegressor(n_estimators=10,random_state=0)#Burada 10 tane farklı decision tree çizmesini istiyoruz ondan bu parametreleri girdik.
rf_reg.fit(X,Y.ravel()) # X bilgisinden Y bilgisini öğren fit sayesinde.

print(rf_reg.predict([[6.6]]))


plt.scatter(X,Y,color='red')
plt.plot(X,rf_reg.predict(X),color='blue')

plt.plot(X,rf_reg.predict(Z),color='green')
plt.plot(x,rf_reg.predict(K),color='yellow')

###############################################################################################################################################################################################
#Tahmin Algoritmalarının Değerlendirilmesi(Evaluation of Prediction)
#Bu değerlendirme aşamasında R-Square (R-Kare) yöntemini kullanırız.
#Peki nedir R-Kare?
#R-Kare =1 - (HATA KARELERİ TOPLAMI)**2/(ORTALAMA FARKLARIN TOPLAMI)**2
#Eğer hata kareleri toplamı 0 ise R-Kare değeri 1 çıkacağından mükemmel bir sonuç alırız.

from sklearn.metrics import r2_score
print("Random Forest R2 DEĞERİ:") # >> Buradaönceki eğitimden öğrendiğimiz random forest regresyonu ile bir r2 metodu gerçekleştirdik.
print(r2_score(Y,rf_reg.predict(X)))

print(r2_score(Y,rf_reg.predict(K)))
print(r2_score(Y,rf_reg.predict(Z)))

#Özet R2 Değerleri
print("--------------------------")
print("lineer R2 DEĞERİ")
print(r2_score(Y,lin_reg.predict(X)))

print("Polynomial  R2 DEĞERİ:") 
print(r2_score(Y,lin_reg2.predict(pol_reg.transform(X))))

print(" SVR  R2 DEĞERİ:")
print(r2_score(y_olcekli,svr_reg.predict(x_olcekli)))

print("Decision Tree R2 DEĞERİ:") 
print(r2_score(Y,r_dt.predict(X)))

print("Random Forest R2 DEĞERİ:")
print(r2_score(Y,rf_reg.predict(X)))









