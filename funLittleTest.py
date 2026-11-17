def process_transaction(amount, account_balance, is_admin):
    if amount <= 0:
        return "Invalid transaction"

    if amount > account_balance:
        return "Insufficient funds"

    if amount > 1000 and not is_admin:
        return "Requires administrator approval"

    if amount > 5000:
        return "High-value transaction"

    return "Transaction successful"


# | Test | Amount | Balance | Admin |
# | --- | --- | --- | --- |
# | 
# | 
# | 
# | 
# |
# |
print("T1 | 100 | 500 | False |")
print(process_transaction(100,500,False))
print("T2 | -10 | 500 | False |")

print(process_transaction(-10,500,False))
print("T3 | 600 | 500 | False |")

print(process_transaction(600,500,False))
print("T4 | 1500 | 3000 | False |")

print(process_transaction(1500,3000,False))
print(" T5 | 1500 | 3000 | True |")

print(process_transaction(1500,3000,True))
print(" T6 | 6000 | 10000 | True |")

print(process_transaction(6000,10000,True))