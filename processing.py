import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer
from collections import Counter
import re


class BBCArticlePreprocessor:
    """
    Class để tiền xử lý bài báo BBC News theo từng câu
    """
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def load_article_from_file(self, filepath):
        """Đọc bài báo từ file .txt"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            print(f"❌ Không tìm thấy file: {filepath}")
            return None
        except Exception as e:
            print(f"❌ Lỗi khi đọc file: {e}")
            return None
    
    def clean_text(self, text):
        """Làm sạch văn bản"""
        # Chuyển thường
        text = text.lower()
        # Loại bỏ URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        # Loại bỏ email
        text = re.sub(r'\S+@\S+', '', text)
        # Loại bỏ số và ký tự đặc biệt, giữ lại khoảng trắng
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        # Loại bỏ khoảng trắng thừa
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize_and_lemmatize(self, text):
        """Tách từ và chuẩn hóa về dạng gốc"""
        words = word_tokenize(text)
        # Lemmatization
        words = [self.lemmatizer.lemmatize(w) for w in words]
        # Loại stopwords và từ quá ngắn
        words = [w for w in words if w not in self.stop_words and len(w) > 2]
        return words
    
    def get_sentences(self, text):
        """Tách thành các câu"""
        return sent_tokenize(text)
    
    def get_statistics(self, text):
        """Thống kê văn bản"""
        sentences = self.get_sentences(text)
        cleaned = self.clean_text(text)
        words = self.tokenize_and_lemmatize(cleaned)
        word_freq = Counter(words)
        
        return {
            'total_sentences': len(sentences),
            'total_words': len(words),
            'unique_words': len(set(words)),
            'avg_words_per_sentence': len(words) / len(sentences) if sentences else 0,
            'most_common_words': word_freq.most_common(10)
        }
    
    def create_transactions_by_sentence(self, text, min_words=2):
        """
        Tạo transactions theo câu
        Mỗi câu = 1 transaction
        
        Parameters:
        - text: văn bản bài báo
        - min_words: số từ tối thiểu trong 1 câu để được giữ lại
        
        Returns:
        - List of transactions (mỗi transaction là 1 dict)
        """
        sentences = self.get_sentences(text)
        transactions = []
        
        for i, sent in enumerate(sentences, 1):
            # Làm sạch câu
            cleaned = self.clean_text(sent)
            # Tách từ và lemmatize
            words = self.tokenize_and_lemmatize(cleaned)
            
            # Chỉ giữ câu có đủ số từ
            if len(words) >= min_words:
                transactions.append({
                    'transaction_id': i,
                    'original_sentence': sent.strip(),
                    'cleaned_sentence': cleaned,
                    'items': words,
                    'item_count': len(words)
                })
        
        return transactions
    
    def save_transactions_to_csv(self, transactions, output_file):
        """
        Lưu transactions vào file CSV (format cho Apriori/FP-Growth)
        Mỗi dòng = 1 transaction, các items cách nhau bằng dấu phẩy
        """
        with open(output_file, 'w', encoding='utf-8') as f:
            for trans in transactions:
                f.write(','.join(trans['items']) + '\n')
    
    def get_transactions_as_list(self, transactions):
        """
        Trả về transactions dưới dạng list of lists
        Format: [['item1', 'item2'], ['item3', 'item4'], ...]
        Dùng trực tiếp trong Python
        """
        return [trans['items'] for trans in transactions]
    
    def display_transactions(self, transactions):
        """Hiển thị tất cả transactions với câu gốc"""
        print(f"\n📋 DANH SÁCH TẤT CẢ TRANSACTIONS:\n")
        print("=" * 100)
        
        for trans in transactions:
            print(f"\nTransaction {trans['transaction_id']}:")
            print(f"  Câu gốc: {trans['original_sentence']}")
            print(f"  Items: {trans['items']}")
            print("-" * 100)


# ============== CHƯƠNG TRÌNH CHÍNH ==============
if __name__ == "__main__":
    
    preprocessor = BBCArticlePreprocessor()
    
    input_file = 'dataset.txt'
    output_file = 'transactions.csv'
    
    print("=" * 80)
    print("TIỀN XỬ LÝ BÀI BÁO BBC NEWS")
    print("=" * 80)
    
    # Đọc file
    article = preprocessor.load_article_from_file(input_file)
    
    if article is None:
        print(f"\n❌ Không tìm thấy file '{input_file}'")
        print("💡 Vui lòng tạo file bài báo BBC và đặt tên là 'dataset.txt'")
        exit()
    
    # Thống kê
    stats = preprocessor.get_statistics(article)
    print(f"\n📊 THỐNG KÊ:")
    print(f"   - Tổng số câu: {stats['total_sentences']}")
    print(f"   - Tổng số từ: {stats['total_words']}")
    print(f"   - Từ duy nhất: {stats['unique_words']}")
    
    # Tạo transactions (giữ TẤT CẢ câu, không bỏ sót)
    transactions = preprocessor.create_transactions_by_sentence(article, min_words=1)
    
    # Hiển thị tất cả
    preprocessor.display_transactions(transactions)
    
    # Lưu file
    preprocessor.save_transactions_to_csv(transactions, output_file)
    
    # Kết quả cuối
    print(f"\n{'=' * 80}")
    print(f"✅ HOÀN THÀNH!")
    print(f"{'=' * 80}")
    print(f"📁 File output: {output_file}")
    print(f"📊 Tổng số transactions: {len(transactions)}")
    print(f"{'=' * 80}")