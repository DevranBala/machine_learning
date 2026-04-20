import pandas as pd
import numpy as np
import matplotlib as plt
from sklearn.metrics import r2_score
import statsmodels.api as sm

veriler=pd.read_csv(r"C:\Users\DEVRAN\Desktop\ml_veri_setleri\yeni_maas_verisi.csv.txt")
print(veriler)

x=veriler.iloc[:,2:5]# bağımsız değişkenler
y=veriler.iloc[:,5:] #bağımlı değişken
X= x.values
Y= y.values


#lineer regresyon
from sklearn.linear_model import LinearRegression

lin_reg=LinearRegression()
lin_reg.fit(X,Y)

model=sm.OLS(lin_reg.predict(X),X)
print(model.fit().summary())

#burada işler değişti biraz çünkü p-value kısmına burada baktık
#ve burada bizden x2 ve x3 kolonlarını yüksek olduğunu söyledi o yüzden üst kısımdan seçeceğimiz aralıkları düzeltmemzi gerekiyor.
#ve bu durumda sadece ilk kolonu alıyoruz bağımsız değişken  olarak çünkü diğer 2 kolon kötü etkiledi.

print("Linear R2  değeri:")
print(r2_score(Y,lin_reg.predict(X)))

#polinomal regresyon
from sklearn.preprocessing import PolynomialFeatures
poly_reg=PolynomialFeatures(degree=4)
x_poly=poly_reg.fit_transform(X)
print(x_poly)
lin_reg2=LinearRegression()
lin_reg2.fit(x_poly,y)


#tahminler



print("poly ols")
model2=sm.OLS(lin_reg2.predict(poly_reg.fit_transform(X)),X)
print(model2.fit().summary())

print("Polynomial  R2 DEĞERİ:") 
print(r2_score(Y,lin_reg2.predict(poly_reg.transform(X))))


#verilerin ölçeklendirilmesi

from sklearn.preprocessing import StandardScaler
sc1=StandardScaler()
x_olcekli=sc1.fit_transform(X)
sc2=StandardScaler()
y_olcekli=sc2.fit_transform(Y)

from sklearn.svm import SVR

svr_reg=SVR(kernel="rbf")
svr_reg.fit(x_olcekli,y_olcekli)


print("svr ols")
model3=sm.OLS(svr_reg.predict(x_olcekli),x_olcekli)
print(model3.fit().summary())

print(" SVR  R2 DEĞERİ:") 
print(r2_score(y_olcekli,svr_reg.predict(x_olcekli)))

#decision regressor

from sklearn.tree import DecisionTreeRegressor
r_dt=DecisionTreeRegressor(random_state=0)
r_dt.fit(X,Y)




print("decision ols")
model4=sm.OLS(r_dt.predict(X),X)
print(model4.fit().summary())

print("Decision Tree R2 DEĞERİ:") 
print(r2_score(Y,r_dt.predict(X)))

#random forest

from sklearn.ensemble import RandomForestRegressor

rf_reg=RandomForestRegressor(n_estimators=10,random_state=0)
rf_reg.fit(X,Y.ravel())


print("random forest ols")
model5=sm.OLS(rf_reg.predict(X),X)
print(model5.fit().summary())

print("Random Forest R2 DEĞERİ:")
print(r2_score(Y,rf_reg.predict(X)))

#ols ler için özetle

#tek parametreli olarak (x=veriler.iloc[:,2:3] eğer böyle yaparsak)
#linear
# R-squared :                   0.942


#polynomial
# R-squared :                   0.759

#svr
# R-squared :                   0.770

#decision
# R-squared :                   0.751

#random forest
# R-squared :                   0.719


#3 parametreli olarak(x=veriler.iloc[:,2:5]eğer birden fazla parametre alırsak)
#linear
# R-squared :                   0.903


#polynomial
# R-squared :                   0.680

#svr
# R-squared :                   0.782

#decision
# R-squared :                   0.679

#random forest
# R-squared :                   0.713


