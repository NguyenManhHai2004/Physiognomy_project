document.addEventListener('DOMContentLoaded', function () {
    initializePage();

    const form = document.querySelector("form");
    if (form) {
        form.addEventListener("submit", function (event) {
            const fileInput = document.querySelector("#file");
            if (!fileInput.files.length) {
                alert("Please upload a face image.");
                event.preventDefault();
                return;
            }

            document.getElementById('loading').style.visibility = 'visible';
            form.style.transform = 'scale(0.98)';
            form.style.opacity = '0.8';
        });
    }

    const fileInput = document.getElementById('file');
    if (fileInput) {
        fileInput.addEventListener('change', handleFileSelection);
    }
});

window.onload = function () {
    const loading = document.getElementById('loading');
    if (loading) loading.style.visibility = 'hidden';
};

function initializePage() {
    document.body.classList.add('fade-in');

    const header = document.querySelector('h1');
    if (header && header.textContent.includes('PHYSIOGNOMY')) {
        createYinYangSymbol();
    }

    addMysticalDecorations();
}

function createYinYangSymbol() {
    const header = document.querySelector('h1');
    if (header && !document.querySelector('.yin-yang')) {
        const yinYang = document.createElement('div');
        yinYang.className = 'yin-yang float';
        header.parentNode.insertBefore(yinYang, header);
    }
}

function addMysticalDecorations() {
    document.querySelectorAll('form').forEach(form => {
        form.addEventListener('mouseenter', () => {
            form.style.transform = 'translateY(-5px)';
            form.style.transition = 'all 0.3s ease';
        });
        form.addEventListener('mouseleave', () => {
            form.style.transform = 'translateY(0)';
        });
    });

    document.querySelectorAll('button').forEach(button => {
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
    const fileInput = event.target;

    if (!file) return;

    fileInput.style.borderColor = '#fbbf24';
    fileInput.style.boxShadow = '0 0 20px rgba(251, 191, 36, 0.3)';
    fileInput.style.transition = 'all 0.3s ease';

    // Kiểm tra file hợp lệ
    if (!file.type.startsWith('image/')) {
        alert('Please select a valid image file.');
        fileInput.value = '';
        resetFileInputStyle(fileInput);
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        alert('File size must be less than 10MB.');
        fileInput.value = '';
        resetFileInputStyle(fileInput);
        return;
    }

    // Tạo/hiển thị ảnh preview
    let previewImg = document.getElementById('preview-image');
    if (!previewImg) {
        previewImg = document.createElement('img');
        previewImg.id = 'preview-image';
        previewImg.style.maxWidth = '300px';
        previewImg.style.marginTop = '20px';
        previewImg.style.borderRadius = '1rem';
        previewImg.style.boxShadow = '0 10px 30px rgba(0,0,0,0.3)';
        previewImg.style.display = 'block';
        previewImg.style.marginLeft = 'auto';
        previewImg.style.marginRight = 'auto';
        fileInput.parentNode.insertBefore(previewImg, fileInput.nextSibling);
    }

    const reader = new FileReader();
    reader.onload = function (e) {
        previewImg.src = e.target.result;
    };
    reader.readAsDataURL(file);

    // Hiệu ứng cho nút submit
    const submitBtn = document.querySelector('button[type="submit"]');
    if (submitBtn) {
        submitBtn.style.boxShadow = '0 0 30px rgba(251, 191, 36, 0.5)';
        submitBtn.style.animation = 'pulse-glow 2s ease-in-out infinite';
    }
}


function resetFileInputStyle(fileInput) {
    fileInput.style.borderColor = 'rgba(251, 191, 36, 0.4)';
    fileInput.style.boxShadow = 'none';
}

// Add CSS animations dynamically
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
`;
document.head.appendChild(style);

document.addEventListener('visibilitychange', function () {
    const animatedElements = document.querySelectorAll('.yin-yang, .float');
    animatedElements.forEach(el => {
        el.style.animationPlayState = document.hidden ? 'paused' : 'running';
    });
});
