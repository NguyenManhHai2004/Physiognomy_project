// Tướng Học I Ching JavaScript

document.addEventListener('DOMContentLoaded', function() {
    // Khởi tạo trang với hiệu ứng huyền bí
    initializePage();
    
    // Xử lý gửi form - giữ logic gốc của bạn
    const form = document.querySelector("form");
    if (form) {
        form.addEventListener("submit", function(event) {
            var fileInput = document.querySelector("#file");
            if (!fileInput.files.length) {
                alert("Vui lòng tải lên một hình ảnh khuôn mặt.");
                event.preventDefault();
            } else {
                // Lưu hình ảnh vào sessionStorage cho trang kết quả
                const file = fileInput.files[0];
                const reader = new FileReader();
                reader.onload = function(e) {
                    sessionStorage.setItem('uploadedImage', e.target.result);
                    sessionStorage.setItem('uploadedImageName', file.name);
                };
                reader.readAsDataURL(file);
                
                // Hiển thị loading spinner khi form được gửi
                const loading = document.getElementById('loading');
                loading.style.visibility = 'visible';
                loading.style.display = 'flex';
            }
        });
    }
    
    // Xác thực file input và phản hồi
    const fileInput = document.getElementById('file');
    if (fileInput) {
        fileInput.addEventListener('change', handleFileSelection);
    }
    
    // Hiển thị hình ảnh đã tải lên trên trang kết quả
    displayUploadedImageOnResults();
});

// Ẩn loading spinner khi trang tải xong
window.onload = function() {
    const loading = document.getElementById('loading');
    loading.style.visibility = 'hidden';
    loading.style.display = 'none';
};

function initializePage() {
    // Thêm animation fade-in cho nội dung chính
    document.body.classList.add('fade-in');
    
    // Tạo biểu tượng yin-yang nếu ở trang chủ
    const header = document.querySelector('h1');
    if (header && header.textContent.includes('TƯỚNG HỌC')) {
        createYinYangSymbol();
    }
    
    // Thêm các yếu tố trang trí huyền bí
    addMysticalDecorations();
}

function createYinYangSymbol() {
    const headerSection = document.querySelector('.header-section');
    if (headerSection && !document.querySelector('.yin-yang')) {
        const yinYang = document.createElement('div');
        yinYang.className = 'yin-yang float';
        
        // Chèn vào đầu phần header
        headerSection.insertBefore(yinYang, headerSection.firstChild);
    }
}

function addMysticalDecorations() {
    // Tăng cường với tích hợp anime.js - animations dự phòng cơ bản
    const forms = document.querySelectorAll('form');
    forms.forEach(form => {
        form.addEventListener('mouseenter', () => {
            form.style.transform = 'translateY(-5px)';
            form.style.transition = 'all 0.3s ease';
        });
        
        form.addEventListener('mouseleave', () => {
            form.style.transform = 'translateY(0)';
        });
    });
    
    const buttons = document.querySelectorAll('button');
    buttons.forEach(button => {
        button.addEventListener('mouseenter', () => {
            button.style.boxShadow = '0 0 30px rgba(251, 191, 36, 0.5)';
            button.style.transition = 'all 0.3s ease';
        });
        
        button.addEventListener('mouseleave', () => {
            button.style.boxShadow = '0 10px 25px rgba(251, 191, 36, 0.2)';
        });
    });
}

function handleFileSelection(event) {
    const file = event.target.files[0];
    const wrapper = document.querySelector('.file-input-wrapper');
    const fileText = document.querySelector('.file-text');
    
    if (file) {
        // Thêm phản hồi trực quan
        wrapper.classList.add('has-file');
        fileText.textContent = file.name;
        
        // Xác thực loại file
        if (!file.type.startsWith('image/')) {
            alert('Vui lòng chọn một file hình ảnh hợp lệ.');
            resetFileInput();
            return;
        }
        
        // Xác thực kích thước file (tối đa 10MB)
        if (file.size > 10 * 1024 * 1024) {
            alert('Kích thước file phải nhỏ hơn 10MB.');
            resetFileInput();
            return;
        }
        
        // Hiển thị xem trước hình ảnh
        showImagePreview(file);
        
        // Thêm hiệu ứng phát sáng cho nút submit khi file được chọn
        const submitBtn = document.querySelector('button[type="submit"]');
        if (submitBtn) {
            submitBtn.style.boxShadow = '0 0 30px rgba(251, 191, 36, 0.5)';
            submitBtn.style.animation = 'pulse-glow 2s ease-in-out infinite';
        }
    } else {
        resetFileInput();
    }
}

function resetFileInput() {
    const wrapper = document.querySelector('.file-input-wrapper');
    const fileText = document.querySelector('.file-text');
    const fileInput = document.getElementById('file');
    
    wrapper.classList.remove('has-file');
    fileText.textContent = 'Chọn hình ảnh';
    fileInput.value = '';
    
    // Xóa xem trước hiện tại
    const existingPreview = document.querySelector('.image-preview-container');
    if (existingPreview) {
        existingPreview.remove();
    }
    
    // Reset nút submit
    const submitBtn = document.querySelector('button[type="submit"]');
    if (submitBtn) {
        submitBtn.style.boxShadow = '0 10px 25px rgba(251, 191, 36, 0.2)';
        submitBtn.style.animation = 'none';
    }
}

function showImagePreview(file) {
    // Xóa xem trước hiện tại
    const existingPreview = document.querySelector('.image-preview-container');
    if (existingPreview) {
        existingPreview.remove();
    }
    
    // Tạo container xem trước
    const previewContainer = document.createElement('div');
    previewContainer.className = 'image-preview-container';
    
    const label = document.createElement('div');
    label.className = 'image-preview-label';
    label.textContent = '🖼️ Hình Ảnh Đã Chọn';
    
    const img = document.createElement('img');
    img.className = 'image-preview';
    img.alt = 'Xem trước hình ảnh đã chọn';
    
    const removeBtn = document.createElement('button');
    removeBtn.className = 'remove-image-btn';
    removeBtn.textContent = 'Xóa Hình Ảnh';
    removeBtn.type = 'button';
    
    // Đọc và hiển thị file
    const reader = new FileReader();
    reader.onload = function(e) {
        img.src = e.target.result;
        previewContainer.classList.add('show');
    };
    reader.readAsDataURL(file);
    
    // Chức năng xóa hình ảnh
    removeBtn.addEventListener('click', function() {
        resetFileInput();
    });
    
    previewContainer.appendChild(label);
    previewContainer.appendChild(img);
    previewContainer.appendChild(removeBtn);
    
    // Chèn sau form
    const form = document.querySelector('form');
    form.parentNode.insertBefore(previewContainer, form.nextSibling);
}

function displayUploadedImageOnResults() {
    // Kiểm tra xem có phải trang kết quả và có hình ảnh đã lưu không
    const isResultsPage = document.querySelector('.results-container');
    const storedImage = sessionStorage.getItem('uploadedImage');
    const storedImageName = sessionStorage.getItem('uploadedImageName');
    
    if (isResultsPage && storedImage) {
        // Tạo container xem trước hình ảnh cho trang kết quả
        const previewContainer = document.createElement('div');
        previewContainer.className = 'image-preview-container show';
        
        const label = document.createElement('div');
        label.className = 'image-preview-label';
        label.textContent = '📸 Chân Dung Đã Phân Tích';
        
        const img = document.createElement('img');
        img.className = 'image-preview';
        img.src = storedImage;
        img.alt = 'Chân dung đã phân tích';
        
        const fileName = document.createElement('div');
        fileName.style.cssText = 'color: rgba(254, 243, 199, 0.7); font-size: 0.9rem; margin-top: 0.5rem;';
        fileName.textContent = storedImageName || 'hinh-anh-da-tai-len.jpg';
        
        previewContainer.appendChild(label);
        previewContainer.appendChild(img);
        previewContainer.appendChild(fileName);
        
        // Chèn sau phần header
        const headerSection = document.querySelector('.header-section');
        headerSection.parentNode.insertBefore(previewContainer, headerSection.nextSibling);
        
        // Xóa hình ảnh đã lưu sau khi hiển thị
        sessionStorage.removeItem('uploadedImage');
        sessionStorage.removeItem('uploadedImageName');
    }
}

// Tăng cường CSS animations với khả năng tương thích anime.js
const style = document.createElement('style');
style.textContent = `
    @keyframes pulse-glow {
        0%, 100% {
            box-shadow: 0 0 20px rgba(251, 191, 36, 0.3);
        }
        50% {
            box-shadow: 0 0 40px rgba(251, 191, 36, 0.6);
        }
    }
    
    .fade-in {
        animation: fadeIn 0.7s ease-out;
    }
    
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(20px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    
    /* Cải thiện màn hình loading */
    #loading {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(15, 23, 42, 0.95);
        display: none;
        justify-content: center;
        align-items: center;
        z-index: 9999;
        backdrop-filter: blur(10px);
    }
    
    /* Biểu tượng bay lơ lửng */
    .floating-symbol {
        user-select: none;
        animation: float-gentle 8s ease-in-out infinite;
    }
    
    @keyframes float-gentle {
        0%, 100% { transform: translateY(0px) rotate(0deg); }
        50% { transform: translateY(-20px) rotate(180deg); }
    }
    
    /* Hạt huyền bí */
    .mystical-particle {
        animation: particle-float 6s ease-in-out infinite;
    }
    
    @keyframes particle-float {
        0%, 100% { opacity: 0; transform: scale(0); }
        50% { opacity: 0.8; transform: scale(1); }
    }
`;
document.head.appendChild(style);

// Xử lý thay đổi visibility của trang để tối ưu hiệu suất
document.addEventListener('visibilitychange', function() {
    const animatedElements = document.querySelectorAll('.yin-yang, .float, .floating-symbol, .mystical-particle');
    
    if (document.hidden) {
        // Tạm dừng animations khi tab không hiển thị
        animatedElements.forEach(el => {
            el.style.animationPlayState = 'paused';
        });
    } else {
        // Tiếp tục animations khi tab trở lại hiển thị
        animatedElements.forEach(el => {
            el.style.animationPlayState = 'running';
        });
    }
});